# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].

"""
StarVLA’s trainer is built directly on native PyTorch + Accelerate + DeepSpeed, keeping the loop explicit and easy to hack.
Conventions:
1. Store runtime state in dicts where possible (simplifies data info, procesing info, config, etc).
2. Use multiple dataloaders to adapt heterogeneous data types / task mixtures.
3. Put each training strategy in its own `trainer_*.py` file (avoid large if‑else chains).
"""

# Standard Library
import argparse
import gc
import json
import os
import time
from datetime import timedelta
from itertools import chain
from pathlib import Path

# Third-Party Libraries
import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.distributed_c10d as _c10d

# NPU support: import torch_npu and enable automatic CUDA→NPU mapping.
# On GPU-only environments this is a no-op (ImportError is silently ignored).
try:
    import torch_npu
    from torch_npu.contrib import transfer_to_npu
except ImportError:
    pass

from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.logging import get_logger
from accelerate.utils import DistributedType, InitProcessGroupKwargs, set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoProcessor

# Local Modules
from starVLA.dataloader import build_dataloader
from starVLA.model.framework.base_framework import build_framework
from starVLA.model.pim_infra import configure_training_infra
from starVLA.model.framework.share_tools import apply_config_compat
from starVLA.training.trainer_utils.config_tracker import AccessTrackedConfig, wrap_config
from starVLA.training.trainer_utils.batch_size import resolve_batch_size, validate_deepspeed_batch_size
from starVLA.training.trainer_utils.checkpoint import TrainingState, check_pim_run, uses_pim_checkpoints
from starVLA.training.trainer_utils.experiment_logger import ExperimentLogger
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils, normalize_dotlist_args, setup_optimizer_and_scheduler

deepspeed_plugin = None if os.environ.get("STARVLA_DISABLE_DEEPSPEED") == "1" else DeepSpeedPlugin()
# Cold first batches can take minutes. DeepSpeed's ZeRO subgroups use the module
# timeout, while Accelerate configures the default process group separately.
_nccl_timeout = timedelta(seconds=int(os.environ.get("STARVLA_NCCL_TIMEOUT_S", "3600")))
_c10d.default_pg_nccl_timeout = _c10d.default_pg_timeout = _nccl_timeout
accelerator = Accelerator(deepspeed_plugin=deepspeed_plugin, kwargs_handlers=[InitProcessGroupKwargs(timeout=_nccl_timeout)])
accelerator.print(accelerator.state)


def _training_barrier(training_accelerator):
    """Tell NCCL which local rank device participates even before its first tensor collective."""
    if not dist.is_initialized():
        training_accelerator.wait_for_everyone()
    elif dist.get_backend() == "nccl" and training_accelerator.device.type == "cuda":
        device_id = training_accelerator.device.index
        dist.barrier(device_ids=[torch.cuda.current_device() if device_id is None else device_id])
    else:
        dist.barrier()


def _unwrap_model(accelerator, model):
    """Avoid importing a broken optional DeepSpeed install in single-GPU mode."""
    if os.environ.get("STARVLA_DISABLE_DEEPSPEED") == "1":
        return model.module if hasattr(model, "module") else model
    return accelerator.unwrap_model(model)


def _get_state_dict(accelerator, model):
    if os.environ.get("STARVLA_DISABLE_DEEPSPEED") == "1":
        return _unwrap_model(accelerator, model).state_dict()
    return accelerator.get_state_dict(model)

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Initialize logger
logger = get_logger(__name__)


WEIGHT_FILES = {"safetensors": "model.safetensors", "pt": "pytorch_model.pt"}


def _save_weights(state_dict, prefix, save_format):
    """Write ``prefix + file name`` via a temporary file, so a crash never leaves a truncated checkpoint."""
    if save_format not in WEIGHT_FILES:
        raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")
    path = prefix + WEIGHT_FILES[save_format]
    partial = path + ".partial"
    if save_format == "safetensors":
        from safetensors.torch import save_file

        save_file(state_dict, partial)
    else:
        torch.save(state_dict, partial)
    os.replace(partial, path)
    return path


def load_fast_tokenizer():
    return AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True)


def setup_directories(cfg) -> Path:
    """Create output directory and checkpoint directory."""
    cfg.output_dir = os.path.join(cfg.run_root_dir, cfg.run_id)
    output_dir = Path(cfg.output_dir)

    if not dist.is_initialized() or dist.get_rank() == 0:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir / "checkpoints", exist_ok=True)

    return output_dir


def prepare_data(cfg, accelerator, output_dir) -> DataLoader:
    """Prepare VLA training data."""
    logger.info(f"Creating VLA Dataset with Mixture `{cfg.datasets.vla_data.data_mix}`")
    vla_train_dataloader = build_dataloader(cfg=cfg, dataset_py=cfg.datasets.vla_data.dataset_py)

    accelerator.dataloader_config.dispatch_batches = False
    if getattr(cfg.datasets.vla_data, 'preprocess_history_images', False):
        accelerator.dataloader_config.non_blocking = True
    if dist.is_initialized():
        _training_barrier(accelerator)
    return vla_train_dataloader


def _flow_inputs(examples, shape, seed, device):
    # Key random inputs by the global validation index so changing batch size or GPU count
    # preserves the noise and flow time used to evaluate each example.
    noise = np.empty(shape, dtype=np.float32)
    times = np.empty(len(examples), dtype=np.float32)
    for row, example in enumerate(examples):
        rng = np.random.default_rng([seed, example["validation_index"]])
        noise[row] = rng.standard_normal(shape[1:], dtype=np.float32)
        times[row] = 0.001 + 0.999 * rng.beta(1.5, 1.0)
    return torch.from_numpy(noise).to(device), torch.from_numpy(times).to(device)


@torch.inference_mode()
def evaluate_pim(model, dataloader, device, seed):
    """Evaluate this rank's held-out windows on replicated (ZeRO-2) weights."""
    flow_sum = action_sum = weighted_count = 0.0
    valid_elements = samples = 0
    was_training = model.training
    model.eval()
    try:
        # A plain DataLoader may draw its worker base seed from torch's CPU RNG.
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            for batch_no, examples in enumerate(dataloader, 1):
                actions = np.stack([example["action"] for example in examples])
                mask = np.stack([example["action_mask"] for example in examples]).astype(bool, copy=False)
                if mask.shape == actions.shape[:2]:
                    mask = np.broadcast_to(mask[..., None], actions.shape)
                noise, times = _flow_inputs(examples, actions.shape, seed, device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = model(examples, noise=noise, time=times)["action_loss"]
                    predictions = model.predict_action(examples, noise=noise)["normalized_actions"]
                if predictions.shape != actions.shape or mask.shape != actions.shape:
                    raise ValueError("PIM validation predictions and masks must match the action targets")
                count = int(mask.sum())
                weight = examples[0].get("validation_weight", 1.0)
                weighted_count += count * weight
                flow_sum += loss.item() * count * weight
                error = np.subtract(predictions[mask], actions[mask], dtype=np.float64)
                action_sum += np.square(error).sum() * weight
                valid_elements += count
                samples += len(examples)
                if batch_no % 100 == 0 and (not dist.is_initialized() or dist.get_rank() == 0):
                    print(f"[validation] rank 0: {batch_no}/{len(dataloader)} batches", flush=True)
    finally:
        model.train(was_training)

    totals = torch.tensor([flow_sum, action_sum, weighted_count, valid_elements, samples], device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(totals)
    flow_sum, action_sum, weighted_count, valid_elements, samples = totals.tolist()
    if samples != len(dataloader.dataset) or valid_elements == 0:
        raise ValueError(f"Incomplete PIM validation: evaluated {int(samples)} of {len(dataloader.dataset)} samples "
                         f"with {int(valid_elements)} valid elements")
    if not np.isfinite([flow_sum, action_sum]).all():
        raise FloatingPointError("PIM validation produced a non-finite metric")
    return {
        "val/flow_loss": flow_sum / weighted_count,
        "val/action_mse": action_sum / weighted_count,
        "val/valid_elements": int(valid_elements),
        "val/samples": int(samples),
    }


class VLATrainer(TrainerUtils):
    def __init__(self, cfg, model, vla_train_dataloader, optimizer, lr_scheduler, accelerator, validation_dataloader=None):
        self.config = cfg
        self.model = model
        self.vla_train_dataloader = vla_train_dataloader
        self.validation_dataloader = validation_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator

        self.completed_steps = 0
        self.micro_batch_size = vla_train_dataloader.batch_size
        self.training_state = None
        self.full_resume = uses_pim_checkpoints(cfg) and cfg.trainer.get("is_resume", False)
        self.attempt_dir = Path(cfg.output_dir)
        if self.full_resume and os.environ.get("PIM_ATTEMPT_ID"):
            self.attempt_dir = self.attempt_dir / "attempts" / os.environ["PIM_ATTEMPT_ID"]

    def prepare_training(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        seed = self.config.seed + rank if hasattr(self.config, "seed") else rank + 3047
        set_seed(seed)

        # Save config snapshots upfront so that even if a later setup step
        # (ckpt load / DeepSpeed init / dataloader build) crashes, the
        # produced run dir is still introspectable / from_pretrained-able.
        if self.full_resume:
            self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        else:
            self._save_initial_configs()
            self._init_checkpointing()
            self._adjust_lr_scheduler_for_resume()

        freeze_modules = (
            self.config.trainer.freeze_modules
            if (self.config and hasattr(self.config.trainer, "freeze_modules"))
            else None
        )
        self.model = self.freeze_backbones(self.model, freeze_modules=freeze_modules)
        self.print_trainable_parameters(self.model)

        self.model, self.optimizer, self.vla_train_dataloader = self.setup_distributed_training(
            self.accelerator,
            self.model,
            self.optimizer,
            self.vla_train_dataloader,
        )

        if self.accelerator.distributed_type == DistributedType.DEEPSPEED:
            validate_deepspeed_batch_size(self.model, self.config, self.accelerator.num_processes)
        if uses_pim_checkpoints(self.config):
            self.training_state = TrainingState(
                self.config, self.model, self.lr_scheduler, self.vla_train_dataloader.dataset
            )
            if self.full_resume:
                self.completed_steps = self.training_state.restore()
                self.accelerator.print(f"Restored full training state at step {self.completed_steps}")
                if self.accelerator.is_main_process and self.attempt_dir != Path(self.config.output_dir):
                    OmegaConf.save(self.config, self.attempt_dir / "config.full.yaml", resolve=True)
        self.experiment_logger = ExperimentLogger(self.config, self.accelerator, training_state=self.training_state)
        _training_barrier(self.accelerator)

    def _init_checkpointing(self):
        """Initialize checkpoint directory and handle checkpoint loading."""
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        pretrained_checkpoint = getattr(self.config.trainer, "pretrained_checkpoint", None)
        is_resume = getattr(self.config.trainer, "is_resume", False)
        self.resume_from_checkpoint = pretrained_checkpoint

        if is_resume:
            resume_from_checkpoint, self.completed_steps = self._get_latest_checkpoint(self.checkpoint_dir)
            if resume_from_checkpoint:
                self.resume_from_checkpoint = resume_from_checkpoint
                self.model = self.load_pretrained_backbones(self.model, self.resume_from_checkpoint, reload_modules=None)
                logger.info(
                    f"Resuming training from checkpoint: {self.resume_from_checkpoint}, steps: {self.completed_steps}"
                )
                return

            logger.warning(f"No valid checkpoint found in {self.checkpoint_dir}. Starting training from scratch.")
            self.completed_steps = 0

        if pretrained_checkpoint:
            reload_modules = getattr(self.config.trainer, "reload_modules", None)
            self.model = self.load_pretrained_backbones(self.model, pretrained_checkpoint, reload_modules=reload_modules)
            self.completed_steps = 0
            self.resume_from_checkpoint = pretrained_checkpoint
            logger.info(f"Loaded pretrained checkpoint: {pretrained_checkpoint}, steps: {self.completed_steps}")
        else:
            logger.info("No pretrained checkpoint provided. Starting training from scratch.")
            self.completed_steps = 0

    def _adjust_lr_scheduler_for_resume(self):
        """Adjust LR scheduler state after resuming from non-zero steps."""
        if self.completed_steps > 0:
            logger.info(f"Adjusting LR scheduler for resume from step {self.completed_steps}")
            for _ in range(self.completed_steps):
                self.lr_scheduler.step()
            logger.info(
                f"LR scheduler adjusted to step {self.completed_steps}, current LR: {self.lr_scheduler.get_last_lr()}"
            )

    def _load_checkpoint(self, checkpoint_path):
        """Load checkpoint."""
        self.accelerator.load_state(checkpoint_path)
        self.accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")

    def _save_checkpoint(self, pending_metrics=None, *, diagnostic=False):
        save_format = getattr(self.config.trainer, "save_format", "pt")
        checkpoint_path = os.path.join(self.checkpoint_dir, f"steps_{self.completed_steps}")

        def save_weights():
            return _save_weights(_get_state_dict(self.accelerator, self.model), checkpoint_path + "_", save_format)

        if self.training_state and not diagnostic:
            self.training_state.save(self.completed_steps, save_weights, pending_metrics)
        elif self.accelerator.is_main_process:
            save_weights()

        if self.accelerator.is_main_process:
            summary_data = {"steps": self.completed_steps}
            with open(os.path.join(self.config.output_dir, "summary.jsonl"), "a") as f:
                f.write(json.dumps(summary_data) + "\n")
            self.accelerator.print(f"✅ Checkpoint saved at {checkpoint_path}")

            if isinstance(self.config, AccessTrackedConfig) and not self.full_resume:
                logger.info("📊 Saving accessed configuration...")
                output_dir = Path(self.config.output_dir)
                self.config.save_accessed_config(output_dir / "config.yaml", use_original_values=False)
                logger.info("✅ Configuration files saved")

        _training_barrier(self.accelerator)

    def _log_metrics(self, metrics):
        """Record training metrics."""
        if self.completed_steps % self.config.trainer.logging_frequency and "val/samples" not in metrics:
            return
        device = self.accelerator.device
        peak_fraction = torch.tensor(torch.cuda.max_memory_reserved(device) / torch.cuda.get_device_properties(device).total_memory,
                                     device=device)
        if dist.is_initialized():
            dist.all_reduce(peak_fraction, op=dist.ReduceOp.MAX)
        if self.accelerator.is_main_process:
            metrics['memory/peak_fraction'] = peak_fraction
            metrics = {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in metrics.items()}
            engine_step = getattr(self.model, "global_steps", None)
            if engine_step is not None:
                metrics["optimizer_step"] = int(engine_step)
            metrics["global_batch_size"] = self.total_batch_size
            self._write_metrics(metrics, self.vla_train_dataloader)

    def _create_data_iterators(self):
        """Create data iterators."""
        self.frame_order = getattr(self.vla_train_dataloader.dataset, "frame_order", None)
        if self.frame_order is not None:
            self.frame_order.start = self.completed_steps * self.total_batch_size
        self.vla_iter = iter(self.vla_train_dataloader)

    def _get_next_batch(self):
        """Get next batch (automatically handle data loop)."""
        try:
            batch_vla = next(self.vla_iter)
        except StopIteration:
            if not hasattr(self, "vla_epoch_count"):
                self.vla_epoch_count = 0
            self.vla_iter, self.vla_epoch_count = TrainerUtils._reset_dataloader(
                self.vla_train_dataloader, self.vla_epoch_count
            )
            batch_vla = next(self.vla_iter)

        return batch_vla

    def train(self, *, gc_freeze_after_steps=0):
        """Execute training loop."""
        # HF from_pretrained leaves the backbone in eval mode. Explicitly switch
        # every submodule so dropout and gradient checkpointing work in training.
        self.model.train()
        self._log_training_config()
        restore_rng = self.full_resume
        if self.full_resume:
            pending = self.training_state.pending_validation()
            if pending is not None:
                self._log_metrics(self._checkpoint_validation(pending))
        if self.completed_steps < self.config.trainer.max_train_steps:
            self._create_data_iterators()
        progress_bar = tqdm(
            total=self.config.trainer.max_train_steps,
            initial=self.completed_steps,
            disable=not self.accelerator.is_local_main_process,
        )

        freeze_step = self.completed_steps + gc_freeze_after_steps if gc_freeze_after_steps > 0 else None
        optimizer_started = time.perf_counter()
        while self.completed_steps < self.config.trainer.max_train_steps:
            t_start_data = time.perf_counter()
            batch_vla = self._get_next_batch()
            if restore_rng:
                # Accelerate lazily constructs the PyTorch iterator on the first next().
                self.training_state.restore_rng()
                restore_rng = False
            t_end_data = time.perf_counter()

            t_start_model = time.perf_counter()
            step_metrics = self._train_step(batch_vla)
            t_end_model = time.perf_counter()

            # Run optimizer-step callbacks once, rather than once per microbatch.
            # In particular, completed_steps stays zero during initial accumulation.
            if not self.accelerator.sync_gradients:
                continue

            progress_bar.update(1)
            self.completed_steps += 1

            if self.accelerator.is_local_main_process:
                progress_bar.set_postfix(
                    {
                        "data_times": f"{t_end_data - t_start_data:.3f}",
                        "model_times": f"{t_end_model - t_start_model:.3f}",
                    }
                )

            eval_due = self.completed_steps % self.config.trainer.eval_interval == 0
            save_due = self.completed_steps % self.config.trainer.save_interval == 0
            if eval_due and not self.training_state:
                step_metrics = self.eval_action_model(step_metrics)

            health_interval = self.config.trainer.get('health_check_interval', 0)
            if health_interval and (self.completed_steps == 1 or self.completed_steps % health_interval == 0):
                module = self.accelerator.unwrap_model(self.model)
                health = module.training_health_check()
                stop = torch.tensor(int(health['stop']), device=self.accelerator.device)
                if dist.is_initialized():
                    dist.all_reduce(stop, op=dist.ReduceOp.MAX)
                if self.accelerator.is_main_process:
                    with open(self.attempt_dir / 'health.jsonl', 'a') as handle:
                        handle.write(json.dumps({'step': self.completed_steps, **health}) + '\n')
                if stop.item():
                    self._save_checkpoint(diagnostic=True)
                    raise RuntimeError('Action decoder collapsed in two consecutive health checks; stopping')

            step_metrics['timing/optimizer_step'] = time.perf_counter() - optimizer_started - step_metrics.get("timing/validation", 0)
            step_metrics["timing/data"] = t_end_data - t_start_data
            step_metrics["timing/model"] = t_end_model - t_start_model
            validate = self.training_state and eval_due and self.validation_dataloader is not None
            if self.training_state and save_due:
                self._save_checkpoint(step_metrics if validate else None)
            if validate:
                step_metrics = self._checkpoint_validation(step_metrics) if save_due else self.eval_action_model(step_metrics)
            self._log_metrics(step_metrics)
            optimizer_started = time.perf_counter()

            if save_due and not self.training_state:
                self._save_checkpoint()

            if self.completed_steps == freeze_step and gc.isenabled():
                # Dedicated training ranks keep the warmed-up heap until process exit.
                del batch_vla, step_metrics
                gc.collect()
                gc.freeze()

            if self.completed_steps >= self.config.trainer.max_train_steps:
                break

        self._finalize_training()

    def _checkpoint_validation(self, metrics):
        if "val/samples" not in metrics:
            if self.validation_dataloader is None:
                raise ValueError("Missing validation loader for pending checkpoint")
            metrics = self.eval_action_model(metrics)
            self.training_state.complete_validation(metrics)
        return metrics

    def eval_action_model(self, step_metrics: dict = None) -> dict:
        if step_metrics is None:
            step_metrics = {}
        if self.validation_dataloader is not None:
            started = time.perf_counter()
            metrics = evaluate_pim(
                _unwrap_model(self.accelerator, self.model), self.validation_dataloader,
                self.accelerator.device, self.config.datasets.vla_data.get("seed", 42),
            )
            step_metrics.update(metrics)
            step_metrics["timing/validation"] = time.perf_counter() - started
            return step_metrics

        if self.config.datasets.vla_data.get("validation_fraction") == 0:
            return step_metrics
        examples = self._get_next_batch()
        if self.frame_order is not None:
            # Evaluation must not consume a scheduled training batch.
            self.vla_iter = chain((examples,), self.vla_iter)
        actions = [example["action"] for example in examples]
        output_dict = _unwrap_model(self.accelerator, self.model).predict_action(
            examples=examples, use_ddim=True, num_ddim_steps=20
        )

        if self.accelerator.is_main_process:
            normalized_actions = output_dict["normalized_actions"]
            actions = np.array(actions)
            num_pots = np.prod(actions.shape)
            score = TrainerUtils.euclidean_distance(normalized_actions, actions)
            step_metrics["mse_score"] = score / num_pots

        del examples
        if dist.is_initialized():
            _training_barrier(self.accelerator)
        return step_metrics

    def _train_step(self, batch_vla, batch_vlm=None):
        """Execute single training step."""
        with self.accelerator.accumulate(self.model):
            self.optimizer.zero_grad()

            with torch.autocast("cuda", dtype=torch.bfloat16):
                output_dict = self.model.forward(batch_vla)
                action_loss = output_dict["action_loss"]
                total_loss = output_dict.get("total_loss", action_loss)

            if not torch.isfinite(total_loss).all():
                raise FloatingPointError("Training produced a non-finite loss")
            self.accelerator.backward(total_loss)

            if self.config.trainer.gradient_clipping is not None:
                self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.trainer.gradient_clipping)

            self.optimizer.step()
            # Only step the LR scheduler when gradients are actually synced
            # (i.e., not mid-accumulation). Without this guard the scheduler
            # runs gradient_accumulation_steps times faster than intended,
            # causing warmup to end too early and cosine decay to bottom out
            # at min_lr well before max_train_steps is reached.
            if self.accelerator.sync_gradients:
                self.lr_scheduler.step()

        metrics = {"action_dit_loss": action_loss.detach()}
        if "fast_token_loss" in output_dict:
            metrics.update(fast_token_loss=output_dict["fast_token_loss"].detach(), total_loss=total_loss.detach())
        if "cot_loss" in output_dict:
            metrics.update(cot_loss=output_dict["cot_loss"].detach(), cot_samples=output_dict["cot_samples"].detach(),
                           total_loss=total_loss.detach())
        if hasattr(self.model, "get_global_grad_norm"):
            norm = self.model.get_global_grad_norm()
            if norm is not None:
                norm = float(norm)
                if not np.isfinite(norm):
                    raise FloatingPointError("Training produced a non-finite gradient norm")
                metrics["grad_norm"] = norm
        return metrics

    def _finalize_training(self):
        """Training end processing."""
        if self.accelerator.is_main_process:
            save_format = getattr(self.config.trainer, "save_format", "pt")
            final_checkpoint = os.path.join(self.config.output_dir, "final_model")
            os.makedirs(final_checkpoint, exist_ok=True)
            _save_weights(_get_state_dict(self.accelerator, self.model), final_checkpoint + os.sep, save_format)
            logger.info(f"Training complete. Final model saved at {final_checkpoint}")

        _training_barrier(self.accelerator)


def configure_gradient_accumulation(cfg, training_accelerator):
    accumulation = int(cfg.trainer.get("gradient_accumulation_steps", 1))
    if accumulation < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    training_accelerator.gradient_accumulation_steps = accumulation
    # This trainer counts optimizer updates and cycles its dataloader indefinitely.
    training_accelerator.gradient_state.plugin_kwargs["sync_with_dataloader"] = False
    if training_accelerator.distributed_type == DistributedType.DEEPSPEED:
        # ZeRO-2 partitions gradients on every microbatch; its no_sync() is invalid.
        # DeepSpeed itself decides when to update, while Accelerate counts those
        # same boundaries for logging, checkpoints and LR scheduling.
        training_accelerator.gradient_state.plugin_kwargs["sync_each_batch"] = True


def main(cfg, *, dedicated_process=False) -> None:
    logger.info("VLA Training :: Warming Up")

    cfg = wrap_config(cfg)
    logger.info("✅ Configuration wrapped for access tracking")

    # The Accelerator is created before CLI config loading. Its default is one
    # microbatch, even when the DeepSpeed JSON specifies a larger accumulation.
    # Keep optimizer-step counters, callbacks and scheduler timing in agreement.
    resolve_batch_size(cfg, accelerator.num_processes)
    configure_gradient_accumulation(cfg, accelerator)

    if uses_pim_checkpoints(cfg):
        check_pim_run(cfg, accelerator)

    output_dir = setup_directories(cfg=cfg)
    if cfg.framework.get("knowledge_insulation", False):
        set_seed(cfg.seed)
    configure_training_infra(cfg)
    vla = build_framework(cfg)
    vla_train_dataloader = prepare_data(cfg=cfg, accelerator=accelerator, output_dir=output_dir)
    validation_dataloader = None
    data = cfg.datasets.vla_data
    if data.dataset_py == "v00_eef_lerobot" and data.get("validation_fraction", 0) > 0:
        interval = cfg.trainer.get("eval_interval")
        if type(interval) is not int or interval < 1:
            raise ValueError("Held-out PIM validation requires trainer.eval_interval to be a positive integer")
        from starVLA.dataloader.v00_sampling import build_pim_validation_dataloader

        validation_dataloader = build_pim_validation_dataloader(vla_train_dataloader, output_dir, accelerator)
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=vla, cfg=cfg)

    trainer = VLATrainer(
        cfg=cfg,
        model=vla,
        vla_train_dataloader=vla_train_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
        validation_dataloader=validation_dataloader,
    )

    trainer.prepare_training()
    gc_warmup = int(cfg.trainer.get("gc_freeze_after_steps", 0)) if dedicated_process else 0
    try:
        trainer.train(gc_freeze_after_steps=gc_warmup)
    finally:
        trainer.experiment_logger.finish()

    logger.info("... and that's all, folks!")
    if dist.is_initialized():
        _training_barrier(accelerator)
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_yaml",
        type=str,
        default="examples/simBenchmarks/SimplerEnv/train_files/starvla_cotrain_oxe.yaml",
        help="Path to YAML config",
    )
    args, clipargs = parser.parse_known_args()

    cfg = OmegaConf.load(args.config_yaml)
    dotlist = normalize_dotlist_args(clipargs)
    cli_cfg = OmegaConf.from_dotlist(dotlist)
    cfg = OmegaConf.merge(cfg, cli_cfg)

    # Normalise legacy YAML keys into the current `version_id == "0.21"` schema.
    # This is idempotent and does not modify framework class signatures.
    # See bar/config_tighten.md for the rationale.
    cfg = apply_config_compat(cfg)

    # Store source config path for later copying to output dir
    cfg.config_yaml = args.config_yaml

    if cfg.is_debug and dist.is_initialized() and dist.get_rank() == 0:
        import debugpy

        debugpy.listen(("127.0.0.1", 10092))  # attach through `ssh -L 10092:localhost:10092`
        print("🔍 Rank 0 waiting for debugger attach on port 10092...")
        debugpy.wait_for_client()

    main(cfg, dedicated_process=True)
