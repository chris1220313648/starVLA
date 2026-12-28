"""Rank-zero JSONL metrics with optional, best-effort SwanLab tracking."""

import json
import logging
import os
from pathlib import Path
from queue import Queue
from threading import Thread
from uuid import uuid4

logger = logging.getLogger(__name__)
_MAX_PENDING = 512


def _api_key():
    key = os.environ.get("SWANLAB_API_KEY", "").strip()
    path = os.environ.get("SWANLAB_API_KEY_FILE")
    if not key and path:
        try:
            key = Path(path).read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            logger.warning("SwanLab credential file unavailable.")
    return key or None


def _remote_run(swanlab, key, workspace, project, run_id):
    # The SDK takes a slug for init(id=...), but Api.run(...).run_id is the server cuid.
    if not isinstance(run_id, str) or not run_id or "/" in run_id:
        raise ValueError("Invalid SwanLab run ID")
    run = swanlab.Api(api_key=key).run(f"{workspace}/{project}/{run_id}")
    if not isinstance(run.run_id, str) or not run.run_id:
        raise ValueError("SwanLab experiment not found")
    return run


def _last_step(run):
    # An empty or partial response must not lower the cutoff for replayed steps.
    keys = {item.key for item in run.series(metric_type="SCALAR", metric_class="CUSTOM")}
    summary = run.summary()
    if not keys or keys != {k for k in summary if not k.startswith("__swanlab__")}:
        raise ValueError("Incomplete SwanLab scalar history")
    steps = [summary[k]["step"] for k in keys]
    if any(type(s) is not int or s < 0 for s in steps):
        raise ValueError("Invalid SwanLab steps")
    return max(steps)


def _track(pending, mode, *, identity_path=None, saved=None, **options):
    # Network calls run off the training thread. Never log SDK exceptions, which
    # can include credentials or request headers.
    try:
        import swanlab

        key = _api_key() if mode == "online" else None
        cutoff = None
        if identity_path:
            if not key:
                logger.warning("SwanLab online mode unavailable. Local metrics only for this attempt.")
                return
            workspace, project = options["workspace"], options["project"]
            # Parallel mode can silently replace "must" with "allow".
            options.update(parallel="none", resume="never")
            if saved is not None:
                remote = _remote_run(swanlab, key, workspace, project, saved["id"])
                if remote.run_id != saved["cuid"]:
                    raise ValueError("SwanLab experiment changed")
                cutoff = _last_step(remote)
                options.update(id=saved["id"], resume="must")
            elif identity_path.exists():
                raise FileExistsError(identity_path)
        elif mode == "online" and not key:
            logger.warning("No SwanLab API key supplied. Recording offline.")
            mode = "offline"
        settings = swanlab.Settings(
            interactive=False,
            api_key=key,
            terminal={"proxy_type": "none"},
            probe={"git": False, "runtime": False, "requirements": False, "conda": False,
                   "monitor": False, "hardware": False},
        )
        policy = "raise" if identity_path else "offline"
        run = swanlab.init(mode=mode, on_online_error=policy, settings=settings, **options)
    except Exception:
        logger.warning("SwanLab initialization failed. Continuing with local metrics.")
        return

    try:
        if identity_path:
            run_id = options.get("id", run.id)
            expected = f"{workspace}/{project}/{run_id}"
            if run.mode != "online" or run.id != run_id or run.path.strip("/").removeprefix("@") != expected:
                raise ValueError("SwanLab run identity mismatch")
            if saved is None:
                remote = _remote_run(swanlab, key, workspace, project, run_id)
                identity = {"workspace": workspace, "project": project, "id": run_id, "cuid": remote.run_id}
                tmp = identity_path.with_suffix(".json.tmp")
                try:
                    tmp.write_text(json.dumps(identity) + "\n", encoding="utf-8")
                    tmp.replace(identity_path)
                finally:
                    tmp.unlink(missing_ok=True)
            else:
                logger.info("SwanLab history ends at step %d. Earlier and equal steps stay local.", cutoff)
        while (record := pending.get()) is not None:
            step, metrics = record
            if cutoff is None or step > cutoff:
                run.log(metrics, step=step)
    except Exception:
        logger.warning("SwanLab logging failed. Continuing with local metrics.")
    finally:
        try:
            run.finish()
        except Exception:
            logger.warning("SwanLab could not finish syncing.")


class ExperimentLogger:
    """Write each step locally and submit a copy to SwanLab when enabled."""

    def __init__(self, cfg, accelerator, *, training_state=None):
        self._path = None
        self._worker = None
        if not accelerator.is_main_process:
            return
        self._training_state = training_state
        checkpoint = training_state.latest if training_state is not None else None
        if training_state is not None:
            self._attempt_id = os.environ.get("PIM_ATTEMPT_ID") or uuid4().hex
        try:
            output = Path(cfg.output_dir)
            self._path = output / "metrics.jsonl"
            if checkpoint is not None and self._path.exists():
                # Keep an interrupted last line separate from the next attempt.
                with self._path.open("ab+") as stream:
                    if stream.tell():
                        stream.seek(-1, os.SEEK_END)
                        if stream.read(1) != b"\n":
                            stream.write(b"\n")
            tracker = getattr(cfg, "swanlab", None)
            mode = os.environ.get("SWANLAB_MODE", "online").strip().lower()
            if not getattr(tracker, "enabled", False) or mode == "disabled":
                return
            identity_path = output / "swanlab_run.json" if training_state is not None and mode == "online" else None
            saved = None
            if identity_path and checkpoint is not None:
                saved = json.loads(identity_path.read_text(encoding="utf-8"))
                if (saved["id"] != checkpoint.get("swanlab_id") or saved["workspace"] != tracker.workspace
                        or saved["project"] != tracker.project):
                    logger.warning("SwanLab identity differs from the checkpoint. Local metrics only.")
                    return
            # The training thread is the sole producer. Reserve one slot for shutdown.
            self._pending = Queue(maxsize=_MAX_PENDING + 1)
            worker = Thread(
                target=_track,
                args=(self._pending, mode),
                kwargs=dict(
                    identity_path=identity_path, saved=saved,
                    project=tracker.project,
                    workspace=tracker.workspace,
                    name=getattr(tracker, "experiment_name", None) or cfg.run_id,
                    log_dir=str(output / "swanlog"),
                ),
                name="swanlab-metrics",
                daemon=True,
            )
            worker.start()
            self._worker = worker
        except Exception:
            if training_state is not None and self._path is None:
                raise
            logger.warning("Could not start experiment logging. Training will continue.")

    def log(self, metrics, *, step):
        if self._path is None:
            return
        try:
            metrics = {k: v.item() if hasattr(v, "item") else v for k, v in metrics.items()}
            local = {}
            if self._training_state is not None:
                local["attempt_id"] = self._attempt_id
                latest = self._training_state.latest
                if latest and "val/samples" in metrics and step == latest["step"]:
                    local["checkpoint_id"] = latest["id"]
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": step, **metrics, **local}) + "\n")
        except Exception as exc:
            if self._training_state is not None:
                raise RuntimeError(f"Could not append step {step} to {self._path}") from exc
            logger.warning("Could not append to metrics.jsonl.")
        if self._worker is not None and self._worker.is_alive():
            if self._pending.qsize() < _MAX_PENDING:
                self._pending.put_nowait((step, metrics))
            else:
                logger.warning("SwanLab backlog full. Skipping remote metrics for this step.")

    def finish(self):
        worker, self._worker = self._worker, None
        if worker is not None and worker.is_alive():
            self._pending.put_nowait(None)
            worker.join(timeout=10)
            if worker.is_alive():
                logger.warning("SwanLab shutdown timed out. Some metrics may be local only.")
