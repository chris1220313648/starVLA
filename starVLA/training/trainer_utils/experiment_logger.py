"""Rank-zero JSONL metrics with optional, best-effort SwanLab tracking."""

import json
import logging
import os
from pathlib import Path
from queue import Queue
from threading import Thread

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


def _track(pending, mode, **options):
    # Network calls run off the training thread. Never log SDK exceptions, which
    # can include credentials or request headers.
    try:
        import swanlab

        key = _api_key() if mode == "online" else None
        if mode == "online" and not key:
            logger.warning("No SwanLab API key supplied. Recording offline.")
            mode = "offline"
        settings = swanlab.Settings(
            interactive=False,
            api_key=key,
            terminal={"proxy_type": "none"},
            probe={"git": False, "runtime": False, "requirements": False, "conda": False,
                   "monitor": False, "hardware": False},
        )
        run = swanlab.init(mode=mode, on_online_error="offline", settings=settings, **options)
    except Exception:
        logger.warning("SwanLab initialization failed. Continuing with local metrics.")
        return

    try:
        while (record := pending.get()) is not None:
            step, metrics = record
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

    def __init__(self, cfg, accelerator):
        self._path = None
        self._worker = None
        if not accelerator.is_main_process:
            return
        try:
            output = Path(cfg.output_dir)
            self._path = output / "metrics.jsonl"
            tracker = getattr(cfg, "swanlab", None)
            mode = os.environ.get("SWANLAB_MODE", "online").strip().lower()
            if not getattr(tracker, "enabled", False) or mode == "disabled":
                return
            # The training thread is the sole producer. Reserve one slot for shutdown.
            self._pending = Queue(maxsize=_MAX_PENDING + 1)
            worker = Thread(
                target=_track,
                args=(self._pending, mode),
                kwargs=dict(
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
            logger.warning("Could not start experiment logging. Training will continue.")

    def log(self, metrics, *, step):
        if self._path is None:
            return
        try:
            metrics = {k: v.item() if hasattr(v, "item") else v for k, v in metrics.items()}
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": step, **metrics}) + "\n")
        except Exception:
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
