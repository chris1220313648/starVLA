"""Build and decode a small balanced fixture of real, already-cleaned windows.

Uses a separate cache and a different statistics key. No dependency on a
published training checkpoint. Run with the same Python as compute_norm_stats.
"""
import argparse
import json
import os
from pathlib import Path
import pickle
import tempfile

import numpy as np
from omegaconf import OmegaConf

import compute_norm_stats as prep
from starVLA.dataloader import v00_eef_lerobot as data
from starVLA.dataloader.v00_histogram import empty_histograms, merge_sparse


def select(source, parent):
    name = source['name']
    # Same mass for each source after applying the 0.1 InternData weight
    # and dropping RH20T's terminal frame (no next-state target).
    n = 1280 if name == 'interndata_a1_sim' else 128 + int(name == 'rh20t')
    for meta in source['subsets']:
        if name == 'galbot' and not meta['root'].endswith('DISK1748/bed_manualUpload_20260406_homestay1.0_23075'):
            continue
        path, index = data.lowdim_paths(meta, parent / 'lowdim')
        if not index.exists():
            continue
        with np.load(index) as z:
            lengths = z['length']
            keep = lengths >= n
            starts = z['frame_offset']
            if name == 'molmoact2':
                # Seed 42 samples local frames 45 and 48. Episode 32145,
                # frame 144 is the annotated towel trajectory in the docs.
                keep &= (z['episode_index'] == 32145) & (starts <= 99) & (starts + lengths >= 99 + n)
            elif name == 'galbot':
                keep &= z['episode_index'] == 7
            chosen = np.flatnonzero(keep)
            if not len(chosen):
                continue
            row = int(chosen[0])
            offset = 99 - int(starts[row]) if name == 'molmoact2' else 0
            base = int(lengths[:row].sum()) + offset
            a = {k: z[k] for k in z.files}
        for key in ['episode_index', 'frame_offset'] + [f'v{i}_{x}' for i in range(len(a['cams']))
                                                         for x in ('chunk', 'file', 'from')]:
            a[key] = a[key][row:row+1].copy()
        a['length'] = np.array([n], np.int64)
        a['frame_offset'][0] += offset
        lo, hi = a['task_offsets'][row:row+2]
        a['task_ids'] = a['task_ids'][lo:hi]
        a['task_offsets'] = np.array([0, hi-lo], np.int64)
        meta = dict(meta)
        meta.pop('segments', None)
        return meta, np.load(path, mmap_mode='r')[base:base+n], a
    raise RuntimeError(f'Missing cleaned smoke window for {name}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, help='Use an in-progress plan when extraction has finished for the selected windows')
    args = parser.parse_args()
    cfg = OmegaConf.load(prep.HERE / 'groundingpipi05_eef20_full.yaml').datasets.vla_data
    parent = prep.REPO / 'playground/Datasets/lowdim' / prep.HERE.name
    root = parent.with_name(parent.name + '_smoke')
    index = json.loads((args.plan or (parent/'index.json')).read_text())
    if data.fingerprint(data.source_settings(cfg)) != index['fingerprint']:
        raise ValueError('Full cache settings differ from training config')
    cfg.update(data_root_dir=str(root), global_batch_size=2, max_episodes_per_subset=1, stats_key='v00_eef20_smoke',
               cot_profile='all')
    settings = data.source_settings(cfg)
    sources, results, hist = [], {}, empty_histograms(data.DIM)
    with prep.writer_lock(root), tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        (root / prep.MANIFEST).unlink(missing_ok=True)
        for i, source in enumerate(index['sources']):
            meta, values, arrays = select(source, parent)
            print('smoke subset', source['name'], meta['root'], arrays['episode_index'], arrays['frame_offset'])
            sources.append(dict(source, subsets=[meta]))
            changed = data.write_lowdim(meta, root/'lowdim', values, arrays)
            n, count, moments, bins = data._full_subset_stats(meta, root/'lowdim', settings)
            merge_sparse(hist, bins)
            results[i] = dict(meta=meta, frames=n, episodes=count, moments=moments, rows=n, changed=changed)
        results['histograms'] = hist
        plan = dict(settings=settings, fingerprint=data.fingerprint(settings), stats_key=cfg.stats_key,
                    normalization=cfg.normalization, sources=sources)
        (work/'plan.json').write_text(json.dumps(plan))
        with (work/'node0.pkl').open('wb') as f:
            pickle.dump(results, f)
        data.finalize(root, work)
        ds = data.V00EEFMixture(cfg)
        rows = [ds[i] for i in range(12)]
        names = [r['source'] for r in rows]
        if ds.failures or any(names.count(s['name']) != 2 for s in sources):
            raise ValueError(f'Unexpected smoke samples {names}, {ds.failures} decode failures')
        labels = '\n'.join(r['cot'] or '' for r in rows)
        for tag in ('<subtask>', '<|box_start|>', '<robot_', '<motion>'):
            if tag not in labels:
                raise ValueError(f'Missing supervision {tag}')
        for r in rows:
            print(r['source'], len(r['image']), 'views', (r['cot'] or '')[:240])
        prep.seal(root, cfg, prep.metadata_digest(settings))
        print('Smoke cache ready', root)


if __name__ == '__main__':
    main()
