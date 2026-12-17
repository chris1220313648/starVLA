"""Launch one RoboTwin PIM ODE recipe or run its single-GPU smoke check."""
import argparse
import ctypes
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def select_cuda_driver():
    # Some cluster images resolve libcuda to an older CUDA compatibility shim.
    # Retry with the installed host driver only for CUDA_ERROR_SYSTEM_DRIVER_MISMATCH.
    if ctypes.CDLL('libcuda.so.1').cuInit(0) != 803:
        return
    version = Path('/sys/module/nvidia/version').read_text().strip()
    library = Path('/usr/lib/x86_64-linux-gnu') / f'libcuda.so.{version}'
    preload = os.environ.get('LD_PRELOAD', '')
    if not library.is_file() or str(library) in preload:
        raise RuntimeError('CUDA runtime and kernel driver versions disagree')
    os.environ['LD_PRELOAD'] = str(library) + (':' + preload if preload else '')
    os.execv(sys.executable, [sys.executable, *sys.argv])


def check_teacher_queries(model, full_sample):
    """Compare independent field queries on a full, real demonstration."""
    import torch

    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        field, start = model._conditioned_field([full_sample])
        actions = torch.as_tensor(full_sample['action'], device=start.device, dtype=start.dtype)
        inputs = torch.cat((start[:, None], actions[None, :-1]), dim=1)
        together = field(inputs)
        # The old one-step FlashAttention path and the isolated parallel path can round
        # differently in bf16. Measure the worst residual relative to the field's scale.
        sample_steps = [0, inputs.shape[1] // 2, inputs.shape[1] - 1]
        single = torch.stack([field(inputs[:, step]) for step in sample_steps], dim=1)
        residual = (together[:, sample_steps] - single).abs().max().item()
        scale = single.abs().max().item()
        if not math.isfinite(residual) or residual > 0.05 * scale + 1e-6:
            raise ValueError(f'Parallel/single field mismatch: max error {residual}, scale {scale}')

        split = inputs.shape[1] // 2
        altered = inputs.clone()
        altered[:, split:] += 0.5
        earlier = field(altered)[:, :split]
        torch.testing.assert_close(earlier, together[:, :split], rtol=0, atol=0)
    return dict(checked_steps=sample_steps, max_abs_error=residual, max_abs_velocity=scale,
                future_inputs_isolated=True)


def smoke(cfg, run):
    import numpy as np
    import torch
    from accelerate.utils import set_seed
    from starVLA.dataloader import build_dataloader
    from starVLA.model.framework.base_framework import baseframework, build_framework
    from starVLA.training.trainer_utils.trainer_tools import TrainerUtils, build_param_lr_groups
    from examples.simBenchmarks.Robotwin.robotwin_eef import EEFNormProcessor

    set_seed(cfg.seed)
    torch.cuda.set_per_process_memory_fraction(0.45)
    loader = build_dataloader(cfg, cfg.datasets.vla_data.dataset_py)
    model = build_framework(cfg)
    TrainerUtils.load_pretrained_backbones(
        model, cfg.trainer.pretrained_checkpoint, cfg.trainer.reload_modules,
        verify_action_model=cfg.trainer.verify_pretrained_action_model,
        verify_backbone=cfg.trainer.verify_pretrained_backbone)
    model.cuda().train()
    before = {name: param.detach().cpu().clone() for name, param in model._watched.items()}
    # Run forward and backward on GPU. Keep the smoke AdamW state on CPU so that
    # concurrent evaluation has room even when validating the full PIM expert.
    groups = build_param_lr_groups(model, cfg)
    pairs = []
    for group in groups:
        cpu_params = []
        for param in group['params']:
            if param.requires_grad:
                master = torch.nn.Parameter(param.detach().to(device='cpu', dtype=torch.float32, copy=True))
                pairs.append((param, master))
                cpu_params.append(master)
        group['params'] = cpu_params
    opt = cfg.trainer.optimizer
    optimizer = torch.optim.AdamW(groups, betas=tuple(opt.betas), eps=opt.eps, weight_decay=opt.weight_decay,
                                  foreach=False)
    ds = loader.dataset
    # One full chunk and one padded chunk from an episode boundary.
    indices = [min(25, ds.ends[0] - 1), ds.ends[0] - 2]
    samples = [ds[index] for index in indices]
    valid_steps = [int(sample['action_mask'].sum()) for sample in samples]
    horizon = cfg.framework.action_model.action_horizon
    if valid_steps[0] != horizon or not 0 < valid_steps[1] < horizon:
        raise ValueError(f'Expected one full chunk and one padded chunk; got {valid_steps}')
    losses, timings, forward_times, backward_times, optimizer_times = [], [], [], [], []
    for sample in samples:
        batch = loader.collate_fn([sample])
        gpu_start, forward_done, backward_done = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        start = time.monotonic()
        gpu_start.record()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = model(batch)['action_loss']
        forward_done.record()
        loss.backward()
        backward_done.record()
        backward_done.synchronize()
        forward_times.append(gpu_start.elapsed_time(forward_done) / 1000)
        backward_times.append(forward_done.elapsed_time(backward_done) / 1000)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite smoke training loss')
        for param, master in pairs:
            if param.grad is not None:
                master.grad = param.grad.detach().to('cpu', dtype=torch.float32)
                param.grad = None
        norm = torch.nn.utils.clip_grad_norm_([p for _, p in pairs], cfg.trainer.gradient_clipping,
                                              error_if_nonfinite=True)
        if float(norm) == 0:
            raise ValueError('Zero gradient on real smoke batch')
        optimizer_start = time.monotonic()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        optimizer_times.append(time.monotonic() - optimizer_start)
        with torch.no_grad():
            for param, master in pairs:
                param.copy_(master)
        torch.cuda.synchronize()
        losses.append(float(loss.detach()))
        timings.append(time.monotonic() - start)
        print(f'Smoke update {len(losses)} loss={losses[-1]:.6g} grad_norm={float(norm):.6g}', flush=True)
    norms = {k: float(v) for k, v in model._gradient_norms.items()}
    if set(norms) != set(model._watched) or any(not math.isfinite(x) or x == 0 for x in norms.values()):
        raise ValueError(f'Expected gradient in each watched module: {norms}')
    changed = {name: int((param.detach().cpu() != before[name]).sum()) for name, param in model._watched.items()}
    if not all(changed.values()):
        raise ValueError(f'Expected a real parameter update in each watched module: {changed}')
    model.eval()
    teacher_checks = check_teacher_queries(model, samples[0]) if cfg.framework.action_model.teacher_forcing else None
    expected = model.predict_action([sample])['normalized_actions']
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        base_loss = model(batch)['action_loss'].item()
        masked = dict(batch[0], action=batch[0]['action'].copy())
        masked['action'][~masked['action_mask']] = 100
        assert model([masked])['action_loss'].item() == base_loss
    ckpt = run / 'final_model' / 'pytorch_model.pt'
    ckpt.parent.mkdir()
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, ckpt)
    del model, pairs, optimizer, groups, batch, masked, loss, cpu_params, param, master
    gc.collect()
    torch.cuda.empty_cache()
    restored = baseframework.from_pretrained(ckpt).cuda().eval()
    actual = restored.predict_action([sample])['normalized_actions']
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    assert actual.shape == (1, 32, 20) and np.isfinite(actual).all()
    processor = EEFNormProcessor(ckpt)
    window = ds._window(indices[-1])
    decoded = processor.unapply_actions(actual[0], anchor=window[2][window[1]])
    if not np.isfinite(decoded).all():
        raise ValueError('Nonfinite decoded EEF20 commands')
    report = dict(variant=cfg.framework.action_model.ode_field, teacher_forcing=cfg.framework.action_model.teacher_forcing,
                  teacher_query_checks=teacher_checks, updates=len(losses), batch_size=1,
                  episode=sample['episode_index'], frame_indices=indices, valid_tail_steps=int(sample['action_mask'].sum()),
                  losses=losses, gradient_norms=norms, seconds_per_smoke_update=timings, optimizer_device='cpu',
                  changed_elements=changed, gpu_forward_seconds=forward_times, gpu_backward_seconds=backward_times,
                  cpu_optimizer_seconds=optimizer_times, padding_loss_invariant=True,
                  gpu_peak_gib=torch.cuda.max_memory_allocated() / 2**30, shape=list(actual.shape),
                  reload_max_abs_diff=float(np.abs(actual-expected).max()), checkpoint=str(ckpt))
    (run / 'smoke.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('field', choices=('mlp', 'expert'))
    parser.add_argument('--teacher-forcing', action='store_true',
                        help='train on the 32 previous demonstration actions in parallel')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--smoke', action='store_true', help='two updates, one GPU, batch size one')
    modes.add_argument('--print-config', action='store_true')
    args = parser.parse_args()
    cfg = OmegaConf.load(HERE / 'pim_0_0_robotwin_clean.yaml')
    data, trainer = cfg.datasets.vla_data, cfg.trainer
    data.data_root_dir = str((ROOT / data.data_root_dir).resolve())
    cfg.framework.qwenvl.base_vlm = str((ROOT / cfg.framework.qwenvl.base_vlm).resolve())
    trainer.pretrained_checkpoint = str((ROOT / trainer.pretrained_checkpoint).resolve())
    cfg.framework.action_model.ode_field = args.field
    cfg.framework.action_model.teacher_forcing = args.teacher_forcing
    data.ode_start, data.fps = True, 50
    trainer.verify_pretrained_backbone = args.field == 'mlp'
    trainer.verify_pretrained_action_model = args.field == 'expert'
    trainer.reload_modules = 'qwen_vl_interface' if args.field == 'mlp' else None
    gpus = os.environ.get('GPUS', os.environ.get('CUDA_VISIBLE_DEVICES', '0,1,2,3,4,5,6,7')).split(',')
    if args.smoke:
        gpus = gpus[:1]
    if not gpus or any(not gpu.strip() for gpu in gpus) or len(set(gpus)) != len(gpus):
        parser.error('GPUS must be a list of distinct device IDs')
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(gpus)
    os.environ.setdefault('WANDB_MODE', 'disabled')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
    if Path('/usr/local/cuda-12.6/bin/nvcc').exists():
        os.environ.setdefault('CUDA_HOME', '/usr/local/cuda-12.6')
    data.per_device_batch_size = 1 if args.smoke else int(os.getenv('BATCH_SIZE', '16'))
    micro = len(gpus) * data.per_device_batch_size
    if micro <= 0 or 128 % micro:
        parser.error('per-device batch times GPU count must divide 128')
    trainer.gradient_accumulation_steps = 1 if args.smoke else 128 // micro
    if not args.print_config:
        select_cuda_driver()
        from examples.simBenchmarks.Robotwin.train_files.robotwin_eef_lerobot_dataset import prepare
        prepare(data.dataset_root, data.data_root_dir, image_input_mode=data.image_input_mode,
                action_representation=data.action_representation, include_random=data.include_random,
                instruction_source=data.instruction_source)
    index = json.loads((Path(data.data_root_dir) / 'index.json').read_text())
    data.pad_epoch_to_batch_size = 0 if args.smoke else 128
    trainer.updates_per_epoch = math.ceil(index['total_samples'] / 128)
    trainer.max_train_steps = 2 if args.smoke else 5 * trainer.updates_per_epoch
    trainer.save_interval = trainer.updates_per_epoch
    if args.smoke:
        trainer.num_warmup_steps = 0
        data.num_workers = 0
    method = f'{args.field}_teacher_forcing' if args.teacher_forcing else args.field
    stage = 'smoke' if args.smoke else '5ep'
    cfg.run_id = f'pim_0_0_robotwin_clean_ode_{method}_{stage}_{time.strftime("%Y%m%d_%H%M%S")}_{os.getpid()}'
    run = ROOT / cfg.run_root_dir / cfg.run_id
    cfg.output_dir = str(run)
    if args.print_config:
        print(OmegaConf.to_yaml(cfg))
        return
    run.mkdir(parents=True)
    OmegaConf.save(cfg, run / 'launch.yaml')
    print(f'Training output: {run}', flush=True)
    if args.smoke:
        OmegaConf.save(cfg, run / 'config.yaml')
        smoke(cfg, run)
        return
    os.environ.pop('STARVLA_DISABLE_DEEPSPEED', None)
    ds = json.loads((ROOT / 'examples/Pretrain/pim_0.0/ds_zero2_fp32_bucket5e8.json').read_text())
    ds['gradient_accumulation_steps'] = trainer.gradient_accumulation_steps
    ds_config = run / 'deepspeed.json'
    ds_config.write_text(json.dumps(ds, indent=2))
    command = [sys.executable, '-m', 'accelerate.commands.launch', '--use_deepspeed',
               '--deepspeed_config_file', str(ds_config), '--zero3_init_flag', 'false', '--mixed_precision',
               'no', '--dynamo_backend', 'no', '--num_machines', '1', '--num_processes', str(len(gpus)),
               '--main_process_port', os.getenv('TRAIN_PORT', '29672'), 'starVLA/training/train_starvla.py',
               '--config_yaml', str(run / 'launch.yaml')]
    with (run / 'train.log').open('w') as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    main()
