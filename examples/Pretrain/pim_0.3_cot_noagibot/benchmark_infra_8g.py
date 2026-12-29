"""Isolated PIM CoT timing loop. Run via benchmark_infra_8g.sh on a single node."""
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

WORLD, LOCAL_BATCH = 8, 65
WARMUP, MEASURED = 20, 100
HERE = Path(__file__).resolve().parent


def monitor(path, command):
    """Keep NVML polling and its I/O out of the training workers."""
    with path.open('x', newline='') as stream, subprocess.Popen(command) as process:
        writer = csv.writer(stream)
        writer.writerow(('unix', 'gpu', 'utilization', 'memory_mib'))
        try:
            import pynvml as nv

            nv.nvmlInit()
            handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(WORLD)]
            while process.poll() is None:
                now = time.time()
                for i, handle in enumerate(handles):
                    writer.writerow((now, i, nv.nvmlDeviceGetUtilizationRates(handle).gpu,
                                     nv.nvmlDeviceGetMemoryInfo(handle).used / 2**20))
                stream.flush()
                time.sleep(0.5)
        except Exception as exc:
            print(f'[benchmark] NVML unavailable, keeping train timings: {exc}', file=sys.stderr)
        return process.wait()


def configure(config, variant, root, cache):
    if variant in ('pf2', 'pf4'):
        config.run_root_dir, config.run_id = str(root), variant
        data = config.datasets.vla_data
        data.data_root_dir = str(cache)
        data.global_batch_size = WORLD * LOCAL_BATCH
        data.profile_io = True
        data.prefetch_factor = int(variant[-1])
        return config
    if variant not in ('A', 'B', 'C'):
        raise ValueError('Choose benchmark variant A, B or C')
    config.run_root_dir, config.run_id = str(root), variant
    config.datasets.vla_data.data_root_dir = str(cache)
    config.datasets.vla_data.global_batch_size = WORLD * LOCAL_BATCH
    config.framework.cot_infra_benchmark = variant
    config.framework.reuse_pim_attention_mask = variant != 'A'
    config.framework.infra.prefix_mlp_unpad = variant == 'C'
    # Preserve the production LR schedule. The benchmark loop stops after 120 updates.
    if (config.framework.cot_loss_weight != 0.1 or config.framework.cot_profile != 'all'
            or config.trainer.gradient_accumulation_steps != 1 or config.swanlab.enabled):
        raise ValueError('Unexpected CoT, accumulation or tracking settings')
    return config


def batch_stats(batch):
    """Hash actual sampled frames and the packed input, including any video fallback."""
    text = batch[0]['pim_prefix'].text
    mask, labels = text['attention_mask'], text['labels']
    valid = int(mask.sum())
    ids = [(row['dataset_name'], int(row['episode_index']), int(row['frame_index'])) for row in batch]
    digest = hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode())
    for tensor in (text['input_ids'], mask, labels):
        digest.update(tensor.numpy().tobytes())
    return dict(fingerprint=digest.hexdigest(), valid_tokens=valid, padded_tokens=mask.numel() - valid,
                cot_tokens=int(labels[:, 1:].ne(-100).sum()))


def verify_health(module):
    health = module.training_health_check()
    for item in health['ranks']:
        updated = item['representative_parameters_updated']
        norms = item['representative_grad_norms']
        if (item['stop'] or not updated or not all(updated.values()) or not norms
                or not all(math.isfinite(v) for v in norms.values())):
            raise RuntimeError(f'Unhealthy training step: {item}')
    return health


def run_loop(self, *, gc_freeze_after_steps=0):
    """Reuse the normal trainer and DeepSpeed step. No production checkpoint or logging callbacks."""
    import torch

    accelerator = self.accelerator
    rank, device = accelerator.process_index, accelerator.device
    if (accelerator.num_processes, self.micro_batch_size, self.total_batch_size) != (WORLD, LOCAL_BATCH, WORLD * LOCAL_BATCH):
        raise ValueError('Unexpected world or batch size')
    if self.completed_steps or self.model.global_steps:
        raise ValueError('Each variant must start from the same base model at step zero')
    module = accelerator.unwrap_model(self.model)
    self.model.train()
    self._create_data_iterators()
    variant = self.config.run_id
    # Compare the actual parameters after distributed initialization, before any updates.
    sampled = torch.cat([p.detach().flatten()[:64].float() for p in module.parameters() if p.requires_grad])
    initial_digest = hashlib.sha256(sampled.cpu().numpy().tobytes()).hexdigest()
    del sampled
    rows = []
    result = dict(variant=variant, rank=rank, world_size=WORLD, global_batch=self.total_batch_size,
                  warmup=WARMUP, measured=MEASURED, initial_digest=initial_digest, steps=rows)
    for step in range(1, WARMUP + MEASURED + 1):
        if step == WARMUP + 1:
            result['warmup_health'] = verify_health(module)
            torch.cuda.synchronize(device)
            accelerator.wait_for_everyone()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            result['start_unix'] = time.time()
            started = time.perf_counter()
        before_data = time.perf_counter()
        batch = self._get_next_batch()
        before_model = time.perf_counter()
        if len(batch) != LOCAL_BATCH:
            raise RuntimeError(f'Expected {LOCAL_BATCH} rows, got {len(batch)}')
        # Identical action noise and diffusion times even if an implementation consumes extra RNG.
        seed = self.config.seed + step * WORLD + rank
        torch.default_generator.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        metrics = self._train_step(batch)
        torch.cuda.synchronize(device)
        after_model = time.perf_counter()
        self.completed_steps += 1
        if not accelerator.sync_gradients or self.model.global_steps != step:
            raise RuntimeError(f'Expected one optimizer update per step, got {self.model.global_steps} at {step}')
        row = dict(step=step, optimizer_step=int(self.model.global_steps), data_s=before_model - before_data,
                   model_s=after_model - before_model, action_loss=float(metrics['action_dit_loss']),
                   cot_loss=float(metrics['cot_loss']), total_loss=float(metrics['total_loss']),
                   grad_norm=float(metrics['grad_norm']), **module.cot_infra_stats, **batch_stats(batch))
        if variant in ('pf2', 'pf4'):
            sources = {}
            for item in batch:
                for name, values in item['io_profile'].items():
                    totals = sources.setdefault(name, {})
                    for key, value in values.items():
                        totals[key] = totals.get(key, 0) + value
            row['sources'] = sources
        rows.append(row)
        if rank == 0 and (step == 1 or step % 10 == 0):
            print(f'[benchmark] {variant} step {step}/{WARMUP+MEASURED}, loss {row["total_loss"]:.5f}, '
                  f'model {row["model_s"]:.3f}s, mask {row["mask_reuse"]}, unpad {row["mlp_unpad"]}', flush=True)
        del batch, metrics
        row['wall_s'] = time.perf_counter() - before_data
    torch.cuda.synchronize(device)
    result.update(elapsed_s=time.perf_counter() - started, end_unix=time.time(),
                  peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                  peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30)
    result['final_health'] = verify_health(module)
    path = Path(self.config.output_dir) / f'rank{rank}.json'
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(result, allow_nan=False))
    pending.replace(path)
    accelerator.wait_for_everyone()
    if rank == 0:
        print(f'[benchmark] {variant} complete. Rank 0 timing window {result["elapsed_s"]:.2f}s', flush=True)


def train(variant, root, cache):
    from accelerate.utils import set_seed
    from omegaconf import OmegaConf
    from starVLA.training import train_starvla as trainer

    config_path = HERE / 'groundingpipi05_eef20_full.yaml'
    cfg = configure(trainer.apply_config_compat(OmegaConf.load(config_path)), variant, root, cache)
    cfg.config_yaml = str(config_path)
    set_seed(cfg.seed)
    # This process exits after one treatment. The shared trainer and launchers stay untouched.
    trainer.VLATrainer.train = run_loop
    trainer.main(cfg, dedicated_process=True)


if __name__ == '__main__':
    if len(sys.argv) >= 4 and sys.argv[1] == 'monitor':
        sys.exit(monitor(Path(sys.argv[2]), sys.argv[3:]))
    elif len(sys.argv) == 5 and sys.argv[1] == 'train':
        if sys.argv[2] in ('pf2', 'pf4'):
            import os
            WORLD = int(os.environ['WORLD_SIZE'])
        train(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        sys.exit('Use benchmark_infra_8g.sh')
