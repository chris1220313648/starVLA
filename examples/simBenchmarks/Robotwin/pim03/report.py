"""Check the completed run, plot the logged loss and stage a BF16 policy on the eval node."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from omegaconf import OmegaConf

STEPS = [10740, 21480, 32220, 42960]
LM_HEAD = 'qwen_vl_interface.model.lm_head.weight'


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(16 << 20), b''):
            h.update(block)
    return h.hexdigest()


def verify(root):
    steps = [json.loads(row)['steps'] for row in (root / 'summary.jsonl').read_text().splitlines()]
    paths = [root / 'checkpoints' / f'steps_{s}_pytorch_model.pt' for s in STEPS]
    if (steps != STEPS or set((root / 'checkpoints').glob('*.pt')) != set(paths)
            or not (root / 'final_model/pytorch_model.pt').samefile(paths[-1])
            or any(p.stat().st_size <= 0 for p in paths)):
        raise ValueError('Expected exactly four completed checkpoints and a link to step 42960')
    rows = [json.loads(row) for row in (root / 'metrics.jsonl').read_text().splitlines()]
    loss = np.array([r['action_dit_loss'] for r in rows])
    epochs = np.array([r['step'] / 4296 for r in rows])
    if (not np.isfinite(loss).all() or rows[-1]['step'] != STEPS[-1]
            or rows[-1]['global_batch_size'] != 128 or rows[-1]['epoch'] != 10):
        raise ValueError('Expected finite loss through epoch 10')
    health = json.loads((root / 'health.jsonl').read_text().splitlines()[-1])
    if health['stop'] or health['step'] < 42900 or any(r['stop'] for r in health.get('ranks', [])):
        raise ValueError('Last training health check missing or failed')
    if (root / 'launch.yaml').exists() and is_cot(OmegaConf.load(root / 'launch.yaml')):
        cot_metrics(rows)
    return epochs, loss, paths[-1]


def is_cot(cfg):
    return cfg.framework.get('cot_training_mode') == 'robotwin_multiview_v1'


def cot_metrics(rows):
    cot = np.array([r['cot_loss'] for r in rows])
    total = np.array([r['total_loss'] for r in rows])
    if (not np.isfinite(cot).all() or not np.isfinite(total).all()
            or any(r['cot_samples'] != r['global_batch_size'] for r in rows)
            or not np.allclose(total, [r['action_dit_loss'] + .1 * r['cot_loss'] for r in rows], atol=1e-6)):
        raise ValueError('Incomplete or inconsistent CoT supervision')
    return cot, total


def report(root, baseline=None):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    epochs, loss, checkpoint = verify(root)
    series = {'Action loss': loss}
    rows = [json.loads(row) for row in (root / 'metrics.jsonl').read_text().splitlines()]
    if 'cot_loss' in rows[0]:
        series['CoT cross-entropy'], series['Total loss'] = cot_metrics(rows)
    fig, axes = plt.subplots(len(series), figsize=(10, 3.5 * len(series)), squeeze=False, layout='constrained')
    fig.suptitle('PIM 0.3   /   RoboTwin Clean')
    for ax, (name, values) in zip(axes[:, 0], series.items()):
        ax.plot(epochs, values, lw=0.6, color='#9bbfd7', alpha=.6, label='Logged loss')
        window = min(50, len(values))
        kernel = np.ones(window) / window
        ax.plot(epochs[window-1:], np.convolve(values, kernel, 'valid'),
                color='#123960', lw=1.6, label=f'{window}-point mean')
        if name == 'Action loss' and baseline:
            prior = [json.loads(s) for s in (baseline / 'metrics.jsonl').read_text().splitlines()]
            if [r['step'] for r in rows] != [r['step'] for r in prior]:
                raise ValueError('Mismatched baseline logging steps')
            ax.plot(epochs[window-1:], np.convolve([r['action_dit_loss'] for r in prior], kernel, 'valid'),
                    color='#b85320', lw=1.3, label='Action-only baseline mean')
        for step in STEPS:
            ax.axvline(step / 4296, color='#697e8f', alpha=0.7, ls='--', lw=1)
        ax.set(xlabel='Epoch', ylabel=name, xticks=range(11))
        if np.min(values) > 0 and np.max(values) > 20 * np.min(values):
            ax.set_yscale('log')
        ax.legend(frameon=False)
        ax.grid(axis='y', alpha=0.15)
    fig.savefig(root / 'loss.png', dpi=160)
    plt.close(fig)
    result = dict(steps=STEPS, final=str(checkpoint), sha256=sha256(checkpoint), last_loss=loss[-1])
    if 'cot_loss' in rows[-1]:
        result.update(last_cot_loss=rows[-1]['cot_loss'], last_total_loss=rows[-1]['total_loss'])
    (root / 'complete.json').write_text(json.dumps(result, indent=2) + '\n')
    print(result)


def export(root, target, smoke=False):
    import torch

    src = root / 'final_model/pytorch_model.pt'
    if not smoke:
        completed = json.loads((root / 'complete.json').read_text())
        if completed['steps'] != STEPS or not src.samefile(completed['final']) or sha256(src) != completed['sha256']:
            raise ValueError('Final checkpoint does not match the completed run')
    stats = json.loads((root / 'dataset_statistics.json').read_text())['robotwin_eef']
    if stats['action_representation'] != 'state_rel_so3' or stats['num_transitions'] != 549787:
        raise ValueError('Incorrect RoboTwin normalization')
    state = torch.load(src, weights_only=True, mmap=True, map_location='cpu')
    cfg = OmegaConf.load(root / 'config.full.yaml')
    if is_cot(cfg):
        if len(state) != 979 or LM_HEAD not in state or not torch.isfinite(state.pop(LM_HEAD)).all():
            raise ValueError('Expected complete CoT checkpoint with a finite language head')
        for key in ('cot_training_mode', 'cot_profile', 'cot_loss_weight', 'cot_prompt'):
            del cfg.framework[key]
        for key in ('cot_profile', 'cot_root'):
            del cfg.datasets.vla_data[key]
        cfg.trainer.drop_pretrained_lm_head = True
    if sum(k.startswith('action_model.') for k in state) != 410 or LM_HEAD in state:
        raise ValueError('Unexpected action policy structure')
    dest = target / 'final_model/pytorch_model.pt'
    dest.parent.mkdir(parents=True, exist_ok=True)
    for key, tensor in state.items():
        if tensor.is_floating_point():
            state[key] = tensor.bfloat16()
            if not torch.isfinite(state[key]).all():
                raise ValueError(f'Non-finite inference tensor {key}')
    # The accessed-only config can omit server-only fields such as normalize_state_on_server.
    OmegaConf.save(cfg, target / 'config.yaml')
    shutil.copyfile(root / 'dataset_statistics.json', target / 'dataset_statistics.json')
    torch.save(state, dest)
    print(f'Exported {len(state)} tensors for inference from {src.resolve()} to {dest}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--export', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.export:
        export(args.root, args.export, args.smoke)
    else:
        report(args.root, args.baseline)
