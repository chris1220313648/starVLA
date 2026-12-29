"""A run's fixed, global sample of held-out PIM action chunks."""
from bisect import bisect_left, bisect_right
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset


def _valid_ranges(mixture, si, ji, episode, length, verified_files, offset=0):
    """Half-open frame ranges after removing bad timestamps from any camera."""
    fps = mixture.sources[si]['subsets'][ji]['fps']
    frames = range(length)
    blocked = []
    for path, start in mixture.validation_video_segments(si, ji, episode):
        rule = mixture.video_reader.files.get(str(path))
        if not rule or not rule['ranges']:
            continue
        if path not in verified_files:
            stat = path.stat()
            verified_files[path] = (stat.st_size, stat.st_mtime_ns) == (rule['size'], rule['mtime_ns'])
        if not verified_files[path]:
            continue

        def timestamp(frame):
            return start + (offset + frame) / fps

        last = timestamp(length - 1)
        for low, high in rule['ranges']:
            if high < timestamp(0) or low > last:
                continue
            # Use the reader's timestamp arithmetic at inclusive endpoints.
            left = bisect_left(frames, low, key=timestamp)
            right = bisect_right(frames, high, lo=left, key=timestamp)
            if left < right:
                blocked.append((left, right))
    cursor = 0
    for left, right in sorted(blocked):
        if cursor < left:
            yield cursor, left
        cursor = max(cursor, right)
    if cursor < length:
        yield cursor, length


def _quotas(probabilities, capacities, count):
    """Largest-remainder allocation with redistribution when a source runs out."""
    weights = np.asarray(probabilities, dtype=np.float64)
    available = np.array(capacities, dtype=np.int64)
    quotas = np.zeros(len(weights), dtype=np.int64)
    remaining = min(count, int(available.sum()))
    while remaining:
        active = np.flatnonzero(available > 0)
        ratio = weights[active]
        if not ratio.any():
            # Enabled sources with only held-out trajectories have no training probability.
            ratio = available[active]
        shares = remaining * ratio / ratio.sum()
        requested = np.floor(shares).astype(np.int64)
        order = np.argsort(-(shares - requested), kind='stable')
        requested[order[:remaining - requested.sum()]] += 1
        take = np.minimum(requested, available[active])
        quotas[active] += take
        available[active] -= take
        remaining -= int(take.sum())
    return quotas


def select_validation_samples(mixture, count):
    """Select (source, subset, episode ID, start frame) without enumerating frames."""
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError('trainer.eval_num_samples must be a positive integer')
    affected_roots = {parent for name in mixture.video_reader.files for parent in Path(name).parents}
    verified_files = {}
    source_ranges, source_ends = [], []
    for si, source in enumerate(mixture.sources):
        spans, ends = [], []
        source_ranges.append(spans)
        source_ends.append(ends)
        if mixture.source_weights[si] == 0:
            continue
        for ji, meta in enumerate(source['subsets']):
            check_video = Path(meta.get('video_root', meta['root'])) in affected_roots
            offsets = meta.get('validation_frame_offsets')
            segments = zip(meta['validation_episodes'], meta['validation_episode_lengths'], strict=True)
            for row, (episode, length) in enumerate(segments):
                if not length:
                    continue
                offset = offsets[row] if offsets else 0
                ranges = (_valid_ranges(mixture, si, ji, episode, length, verified_files, offset)
                          if check_video else [(0, length)])
                for start, stop in ranges:
                    if stop > start:
                        spans.append((ji, episode, offset + start))
                        ends.append((ends[-1] if ends else 0) + stop - start)

    capacities = [ends[-1] if ends else 0 for ends in source_ends]
    quotas = _quotas(mixture.source_p, capacities, count)
    rng = random.Random(mixture.seed)
    samples = []
    for si, (ends, spans, capacity, quota) in enumerate(zip(source_ends, source_ranges, capacities, quotas)):
        for offset in rng.sample(range(capacity), int(quota)):
            i = bisect_right(ends, offset)
            ji, episode, start = spans[i]
            frame = start + offset - (ends[i - 1] if i else 0)
            samples.append((si, ji, episode, frame))
    if not samples:
        raise ValueError('PIM validation split has no usable action chunks in enabled sources')
    rng.shuffle(samples)
    return samples


def select_geometry_samples(mixture, count, main_samples):
    """Supplement sparse geometry from held-out segments only, without changing main quotas."""
    from starVLA.dataloader.pim_cot import COMBINED_PROFILES

    if type(count) is not int or count <= 0 or mixture.cot_profile not in (*COMBINED_PROFILES, 'bbox_point'):
        raise ValueError('Geometry validation requires a positive per-type count and combined or bbox_point CoT')
    excluded = set(map(tuple, main_samples))
    candidates = {'exact': set(), 'future': set()}
    verified_files = {}
    for si, source in enumerate(mixture.sources):
        if mixture.source_weights[si] == 0:
            continue
        for ji, meta in enumerate(source['subsets']):
            if not meta['validation_episodes']:
                continue
            reader = mixture.cot_reader(si, ji)
            if reader.root is None or not (reader.root / 'bbox_point').is_dir():
                continue
            subset = mixture.subset(si, ji)
            offsets = meta.get('validation_frame_offsets')
            segments = zip(meta['validation_episodes'], meta['validation_episode_lengths'], strict=True)
            for row, (episode, length) in enumerate(segments):
                if not length:
                    continue
                offset = offsets[row] if offsets else 0
                ep = subset.episodes.iloc[subset.validation_row(episode, offset)]
                ranges = list(_valid_ranges(mixture, si, ji, episode, length, verified_files, offset))
                for frame, mode in reader.geometry_frames(meta, ep):
                    ref = (si, ji, episode, frame)
                    if ref not in excluded and any(a <= frame - offset < b for a, b in ranges):
                        candidates[mode].add(ref)
    rng = random.Random(mixture.seed)
    samples = []
    for mode, refs in candidates.items():
        available = sorted(refs - excluded)
        chosen = rng.sample(available, min(count, len(available)))
        samples.extend((ref, mode) for ref in chosen)
        excluded.update(chosen)
    rng.shuffle(samples)
    return samples


def _save_samples(mixture, count, output_dir, main_samples=None):
    from .v00_eef_lerobot import write_atomic

    if main_samples is None:
        samples = select_validation_samples(mixture, count)
        path = Path(output_dir) / 'validation_samples.json'
    else:
        pairs = select_geometry_samples(mixture, count, main_samples)
        samples = [ref for ref, mode in pairs]
        path = Path(output_dir) / 'validation_geometry_samples.json'
    manifest = {
        'index_fingerprint': mixture.index['fingerprint'], 'seed': mixture.seed, 'sample_limit': count,
        'source_names': [source['name'] for source in mixture.sources],
        'subset_roots': {f'{si}/{ji}': mixture.sources[si]['subsets'][ji]['root'] for si, ji, _, _ in samples},
        'columns': ['source_index', 'subset_index', 'episode_index', 'frame_index'],
        'samples': [list(row) for row in samples],
    }
    if main_samples is not None:
        manifest['modes'] = [mode for ref, mode in pairs]
        manifest['sample_limit_per_type'] = manifest.pop('sample_limit')
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError(f'Validation samples differ from this run\'s saved manifest: {path}')
    else:
        write_atomic(path, json.dumps(manifest) + '\n')
    return samples


class _ValidationSamples(Dataset):
    def __init__(self, mixture, samples, include_targets=False):
        self.mixture = mixture
        self.samples = samples
        self.include_targets = include_targets

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.mixture.validation_sample(*self.samples[index], include_cot_targets=self.include_targets)
        sample['validation_index'] = index
        return sample


def build_pim_validation_dataloader(cfg, train_dataloader, output_dir, accelerator, *, main_samples=None):
    """Use the training collator, but shard sample IDs before batching, without padding."""
    mixture = train_dataloader.dataset
    count = (cfg.trainer.get('eval_num_samples', 4096) if main_samples is None
             else cfg.trainer.get('eval_cot_geometry_per_type', 0))
    if dist.is_initialized():
        result = [None, None]
        if dist.get_rank() == 0:
            try:
                result[0] = _save_samples(mixture, count, output_dir, main_samples)
            except Exception as exc:
                result[1] = f'{type(exc).__name__}: {exc}'
        dist.broadcast_object_list(result, src=0)
        samples, error = result
        if error:
            raise RuntimeError(f'Could not prepare PIM validation samples: {error}')
    else:
        samples = _save_samples(mixture, count, output_dir, main_samples)
    dataset = _ValidationSamples(mixture, samples, include_targets=cfg.trainer.get('eval_cot_generate', False))
    return DataLoader(
        dataset, batch_size=train_dataloader.batch_size, collate_fn=train_dataloader.collate_fn,
        sampler=range(accelerator.process_index, len(dataset), accelerator.num_processes),
        num_workers=train_dataloader.num_workers, pin_memory=train_dataloader.pin_memory,
        generator=torch.Generator().manual_seed(mixture.seed),
    )
