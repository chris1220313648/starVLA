"""Verify the six-step smoke, including the persisted model, on CPU."""
import argparse
import json
import math
from pathlib import Path

import torch
from omegaconf import OmegaConf
from safetensors import safe_open


def check(run):
    cfg = OmegaConf.load(run / 'config.full.yaml')
    weight = cfg.framework.cot_loss_weight
    if cfg.framework.cot_profile != 'all' or weight != 0.1:
        raise ValueError('Expected all four targets with weight 0.1')

    def records(name):
        rows = [json.loads(line) for line in (run / name).read_text().splitlines()]
        if [row['step'] for row in rows] != list(range(1, 7)):
            raise ValueError(f'{name} must contain exactly steps 1 through 6')
        return rows

    metrics = records('metrics.jsonl')
    health = records('health.jsonl')
    for row, status in zip(metrics, health):
        step = row['step']
        if row['optimizer_step'] != step or row['global_batch_size'] != 2 or row['cot_samples'] != 2:
            raise ValueError(f'Unexpected step or sample count at step {step}')
        if not all(math.isfinite(row[k]) and row[k] > 0
                   for k in ('grad_norm', 'cot_loss', 'action_dit_loss', 'total_loss')):
            raise ValueError(f'Invalid gradient or loss at step {step}')
        if not math.isclose(row['total_loss'], row['action_dit_loss'] + weight * row['cot_loss'], rel_tol=1e-6):
            raise ValueError(f'Incorrect CoT weighting at step {step}')
        if status['stop'] or not all(math.isfinite(v) for v in status['representative_grad_norms'].values()):
            raise ValueError(f'Unhealthy gradients at step {step}')
    for part in ('backbone', 'expert', 'decoder', 'state', 'time'):
        if not health[-1]['representative_parameters_updated'][part]:
            raise ValueError(f'No update detected for {part}')

    path = run / 'final_model/pytorch_model.pt'
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    base = Path(cfg.framework.qwenvl.base_vlm)
    key = 'model.language_model.layers.0.self_attn.k_proj.weight'
    shard = json.loads((base / 'model.safetensors.index.json').read_text())['weight_map'][key]
    with safe_open(base / shard, framework='pt', device='cpu') as model:
        before = model.get_tensor(key)
    after = state['qwen_vl_interface.model.' + key]
    decoder = state['action_model.action_out_proj.weight']
    if before.shape != after.shape or torch.equal(before, after):
        raise ValueError('Backbone weights differ in shape or were never updated')
    if not torch.isfinite(after).all() or not torch.isfinite(decoder).all():
        raise ValueError('Invalid saved backbone or action decoder')
    print(f'Verified 6 updates, 12 supervised samples, {len(state)} checkpoint entries, '
          f'peak {max(s["peak_allocated_gib"] for s in health):.2f} GiB')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    check(parser.parse_args().run)
