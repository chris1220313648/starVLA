"""PIM ZeRO-2 checkpoints. Only latest.json commits a resumable update."""
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import torch.distributed as dist
from accelerate.utils import DistributedType, set_seed
from omegaconf import OmegaConf


def check_pim_run(cfg, accelerator):
    """Reject an invalid launch before creating files or loading the model."""
    data = cfg.datasets.vla_data
    if accelerator.distributed_type != DistributedType.DEEPSPEED or "global_batch_size" not in data:
        raise ValueError("Full training state requires DeepSpeed and global_batch_size")
    if data.get("sampling") != "weighted_without_replacement":
        raise ValueError("Full training state requires weighted_without_replacement sampling")
    if not cfg.get("run_id"):
        raise ValueError("Set run_id before starting or resuming a training run")
    run = Path(cfg.run_root_dir) / cfg.run_id
    latest = run / "checkpoints/latest.json"
    if not cfg.trainer.get("is_resume"):
        if (run / "config.full.yaml").exists() or latest.exists():
            raise FileExistsError(f"Existing training run: {run}. Use --trainer.is_resume true")
        return
    if not latest.is_file():
        raise FileNotFoundError(f"Cannot resume without a full training state: {latest}")
    saved = json.loads(latest.read_text())["signature"]
    if saved["global_batch_size"] != data.global_batch_size:
        raise ValueError("global_batch_size must match the original run")
    if saved["statistics"] != _digest(json.loads((run / "dataset_statistics.json").read_text())):
        raise ValueError(f"Normalization statistics changed in {run}")
    required = ["config.full.yaml", "config.yaml"]
    if data.get("validation_fraction"):
        required.append("validation_samples.json")
    for name in required:
        if not (run / name).is_file():
            raise FileNotFoundError(f"Cannot resume without {run / name}")


def _atomic_json(path, data):
    tmp = path.with_suffix(".partial")
    with tmp.open("w") as out:
        json.dump(data, out, allow_nan=False)
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)


def _scalars(metrics):
    return {k: v.item() if torch.is_tensor(v) else v for k, v in metrics.items()}


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _file_digest(path):
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or invalid checkpoint file: {path}")
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _collect(fn, *, main=False):
    """Report rank-local I/O errors to all peers before the next collective."""
    rank = dist.get_rank()
    try:
        result = fn() if not main or rank == 0 else None
        status = (None, result)
    except Exception as exc:
        status = (f"Rank {rank}: {type(exc).__name__}: {exc}", None)
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, status)
    for error, _ in gathered:
        if error:
            raise RuntimeError(error)
    return gathered[0][1] if main else [result for _, result in gathered]


def _signature(cfg, engine, dataset):
    config = OmegaConf.to_container(cfg, resolve=True)
    data = config["datasets"]["vla_data"]
    trainer = config["trainer"]
    for key in ("num_workers", "data_root_dir"):
        data.pop(key, None)
    for key in ("is_resume", "save_interval", "eval_interval", "logging_frequency", "gc_freeze_after_steps",
                "pretrained_checkpoint", "reload_modules", "health_check_interval"):
        trainer.pop(key, None)
    names = {param: name for name, param in engine.module.named_parameters()}
    layout = [[(names[p], list(p.shape), str(p.dtype)) for p in group] for group in engine.optimizer.bit16_groups]
    return {
        "run_id": cfg.run_id, "global_batch_size": data["global_batch_size"], "seed": cfg.seed,
        "framework": _digest(config["framework"]), "trainer": _digest(trainer),
        "data": _digest(data), "index": _digest(dataset.index), "statistics": _digest(dataset.stats_all),
        "parameter_groups": _digest(layout),
    }


class TrainingState:
    """One native DeepSpeed checkpoint per save, one retained optimizer generation."""

    def __init__(self, cfg, engine, scheduler, dataset):
        self.engine, self.scheduler = engine, scheduler
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.root = Path(cfg.output_dir) / "checkpoints"
        self.pointer = self.root / "latest.json"
        if engine.zero_optimization_stage() != 2 or engine.gradient_accumulation_steps() != 1:
            raise ValueError("PIM training state requires ZeRO-2 and gradient_accumulation_steps=1")
        if not engine.zero_load_from_fp32_weights() or engine.fp16_enabled() or engine.bfloat16_enabled():
            raise ValueError("Use the PIM ZeRO-2 FP32 configuration to preserve AdamW master weights")
        if dataset.frame_order is None:
            raise ValueError("Full resume requires weighted_without_replacement sampling")
        self.signature = _signature(cfg, engine, dataset)
        if len(set(_collect(lambda: _digest(self.signature)))) != 1:
            raise ValueError("Inconsistent run, data or optimizer configuration across ranks")
        self.batch = self.signature["global_batch_size"]
        self.latest = None
        self.rng = None

    def _check_update(self, step):
        engine = self.engine
        if engine.global_steps != step or engine.global_samples != step * self.batch or engine.skipped_steps:
            raise ValueError(f"DeepSpeed step/sample count mismatch at step {step}")
        groups = engine.optimizer.optimizer.param_groups
        if self.scheduler.last_epoch != step or self.scheduler.get_last_lr() != [g["lr"] for g in groups]:
            raise ValueError(f"Scheduler/optimizer mismatch at step {step}")
        for group in groups:
            master, = group["params"]
            state = engine.optimizer.optimizer.state[master]
            # Universal loads Adam's scalar on CPU. Fused AdamW needs it on the parameter device.
            if group["fused"]:
                state["step"] = state["step"].to(device=master.device, dtype=torch.float32)
            if state["step"].item() != step or master.dtype != torch.float32:
                raise ValueError(f"Invalid AdamW step or FP32 master at step {step}")
            for key in ("exp_avg", "exp_avg_sq"):
                value = state[key]
                if value.shape != master.shape or value.device != master.device or value.dtype != master.dtype:
                    raise ValueError(f"Incomplete AdamW {key} at step {step}")

    def _files(self, folder, meta):
        # Distribute integrity checks over the *current* ranks, including after resizing.
        files = [folder / "mp_rank_00_model_states.pt", self.root / meta["weights"]]
        for rank in range(meta["world_size"]):
            files.append(folder / f"zero_pp_rank_{rank}_mp_rank_00_optim_states.pt")
            files.append(folder / f"rng_{rank}.pt")
        shards = _collect(lambda: {p.name: _file_digest(p) for p in files[self.rank::self.world]})
        return {name: digest for shard in shards for name, digest in shard.items()}

    def _save_rng(self, stage):
        state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
        if self.engine.device.type == "cuda":
            state["cuda"] = torch.cuda.get_rng_state(self.engine.device)
        torch.save(state, stage / f"rng_{self.rank}.pt")

    def save(self, step, save_weights, pending_metrics=None):
        def prepare():
            if self.latest is not None and step <= self.latest["step"]:
                raise ValueError("Checkpoint step must advance")
            tag = f"steps_{step}_optim"
            metrics = _scalars(pending_metrics) if pending_metrics is not None else None
            try:
                experiment = json.loads((self.root.parent / "swanlab_run.json").read_text())["id"]
            except (OSError, ValueError, TypeError, KeyError):
                experiment = None
            stage = Path(tempfile.mkdtemp(prefix=f".{tag}-", dir=self.root))
            (stage / tag).mkdir()
            return stage.name, {
                "version": 1, "id": uuid4().hex, "tag": tag, "step": step, "world_size": self.world,
                "signature": self.signature, "samples": step * self.batch, "validation": metrics, "swanlab_id": experiment,
            }

        _collect(lambda: self._check_update(step))
        stage_name, meta = _collect(prepare, main=True)
        stage = self.root / stage_name
        folder = stage / meta["tag"]
        try:
            _collect(lambda: self._save_rng(folder))
            client = {"pim_state": meta, "pim_scheduler": self.scheduler.state_dict()}
            # DeepSpeed uses internal barriers. Let rank failures abort torchrun
            # directly instead of entering an unmatched error collective.
            if not self.engine.save_checkpoint(str(stage), tag=meta["tag"], client_state=client, save_latest=False):
                raise RuntimeError("DeepSpeed failed to save training state")
            weights = _collect(save_weights, main=True)
            meta["weights"] = Path(weights).name
            meta["files"] = self._files(folder, meta)
            _collect(lambda: self._publish(folder, meta), main=True)
            self.latest = meta
        finally:
            if self.rank == 0:
                shutil.rmtree(stage, ignore_errors=True)

    def _publish(self, stage, meta):
        target = self.root / meta["tag"]
        _atomic_json(stage / "manifest.json", meta)
        if target.exists():
            # A crash after rename but before publishing latest.json can leave an orphan.
            old = json.loads((target / "manifest.json").read_text())
            if old["signature"] != self.signature or old["tag"] != target.name:
                raise ValueError(f"Refusing to overwrite unrelated checkpoint: {target}")
            shutil.rmtree(target)
        stage.rename(target)
        _atomic_json(self.pointer, meta)
        if self.latest:
            shutil.rmtree(self.root / self.latest["tag"])

    def _read_latest(self):
        meta = json.loads(self.pointer.read_text())
        step, world = meta["step"], meta["world_size"]
        if (meta["version"] != 1 or type(step) is not int or step < 1 or type(world) is not int or world < 1
                or self.batch % world or meta["samples"] != step * self.batch or meta["tag"] != f"steps_{step}_optim"
                or meta["weights"] not in (f"steps_{step}_pytorch_model.pt", f"steps_{step}_model.safetensors")):
            raise ValueError("Invalid training state manifest or global_batch_size")
        for key, value in self.signature.items():
            if value != meta["signature"][key]:
                raise ValueError(f"Resume mismatch: {key}")
        folder = self.root / meta["tag"]
        if folder.is_symlink() or json.loads((folder / "manifest.json").read_text()) != meta:
            raise ValueError("Checkpoint does not match latest.json")
        return meta

    def _convert(self, folder, target):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
        for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
            env.pop(key, None)
        subprocess.run([
            sys.executable, "-m", "deepspeed.checkpoint.ds_to_universal",
            "--input_folder", str(folder), "--output_folder", str(target),
            "--inject_missing_state", "--num_extract_workers", "1", "--num_merge_workers", "1",
        ], env=env, check=True)
        for group in self.engine.optimizer.bit16_groups:
            for param in group:
                name = self.engine.optimizer.param_names[param]
                for key in ("fp32", "exp_avg", "exp_avg_sq", "step"):
                    path = target / "zero" / name / f"{key}.pt"
                    if not path.is_file() or not path.stat().st_size:
                        raise ValueError(f"Missing converted AdamW state: {path}")

    def _load(self, source, universal):
        engine = self.engine
        if universal:
            # Universal ZeRO-2 only copies optimizer-managed parameters. Restore the
            # complete module as well, including frozen parameters and buffers.
            path = source / "mp_rank_00_model_states.pt"

            def restore_module():
                module = torch.load(path, weights_only=False, map_location="cpu", mmap=True)["module"]
                engine.module.load_state_dict(module, strict=True)

            _collect(restore_module)
        config = engine._config
        previous = config.load_universal_checkpoint
        config.load_universal_checkpoint = universal
        try:
            path, client = engine.load_checkpoint(str(source.parent), tag=source.name, load_lr_scheduler_states=False)
        finally:
            config.load_universal_checkpoint = previous
        _collect(lambda: self._restore_client(path, client, source, universal))

    def _restore_client(self, path, client, source, universal):
        meta = self.latest
        if not path or client["pim_state"] != {k: v for k, v in meta.items() if k not in ("files", "weights")}:
            raise ValueError("DeepSpeed returned a different checkpoint")
        self.scheduler.load_state_dict(client["pim_scheduler"])
        self._check_update(meta["step"])
        if not universal:
            self.rng = torch.load(source / f"rng_{self.rank}.pt", map_location="cpu", weights_only=False)

    def restore(self):
        meta = self.latest = _collect(self._read_latest, main=True)
        folder = self.root / meta["tag"]
        if self._files(folder, meta) != meta["files"]:
            raise ValueError("Checkpoint file checksum mismatch")
        if meta["world_size"] == self.world:
            self._load(folder, False)
        else:
            # The converter also writes latest_universal in the output's parent.
            temp = Path(_collect(lambda: tempfile.mkdtemp(prefix=".convert-", dir=self.root), main=True))
            try:
                _collect(lambda: self._convert(folder, temp / "uc"), main=True)
                self._load(temp / "uc", True)
            finally:
                if self.rank == 0:
                    shutil.rmtree(temp, ignore_errors=True)
        return meta["step"]

    def restore_rng(self):
        """Call after logger, pending validation and train iterator initialization."""
        if self.rng is None:
            seed = int(np.random.SeedSequence(
                [self.signature["seed"], self.latest["step"], self.rank]
            ).generate_state(1)[0])
            set_seed(seed)
        else:
            random.setstate(self.rng["python"])
            np.random.set_state(self.rng["numpy"])
            torch.set_rng_state(self.rng["torch"])
            if self.engine.device.type == "cuda":
                torch.cuda.set_rng_state(self.rng["cuda"], self.engine.device)

    def complete_validation(self, metrics):
        meta = self.latest
        path = self.root / meta["tag"] / "validation.json"

        def commit():
            _atomic_json(path, {"id": meta["id"], "step": meta["step"], "metrics": _scalars(metrics)})

        _collect(commit, main=True)

    def pending_validation(self):
        """Return saved step metrics to validate or log, or None if already logged."""
        meta = self.latest
        if meta["validation"] is None:
            return None

        def read():
            path = self.root / meta["tag"] / "validation.json"
            if not path.exists():
                return meta["validation"].copy()
            result = json.loads(path.read_text())
            if (result["id"] != meta["id"] or result["step"] != meta["step"]
                    or not result["metrics"].get("val/samples")):
                raise ValueError("Invalid validation record for this checkpoint")
            log = self.root.parent / "metrics.jsonl"
            if log.exists():
                with log.open() as stream:
                    for line in stream:
                        if meta["id"] in line:
                            try:
                                row = json.loads(line)
                            except ValueError:
                                continue  # interrupted append
                            if row.get("checkpoint_id") == meta["id"] and row.get("step") == meta["step"]:
                                return None
            return result["metrics"]

        return _collect(read, main=True)
