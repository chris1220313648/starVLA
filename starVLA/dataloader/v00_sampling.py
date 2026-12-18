"""Deterministic weighted batches of single frames, without replacement within each source."""

import bisect
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from functools import lru_cache
import hashlib
from itertools import accumulate
import math
import os
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.distributed as dist


def _exclude_video(keep, meta, episodes, ends, ranges):
    """Use exactly the timestamps and inclusive endpoints used by Subset.frame_images."""
    offsets = episodes.get('frame_offset')
    for i, cam in enumerate(episodes['cams'].tolist()):
        chunks, files, starts = (episodes[f'v{i}_{k}'] for k in ('chunk', 'file', 'from'))
        for e, start in enumerate(starts[:len(ends)]):
            path = Path(meta['root']) / meta['video_path'].format(
                video_key='observation.images.' + cam, chunk_index=int(chunks[e]), file_index=int(files[e]))
            intervals = ranges.get(str(path))
            if not intervals:
                continue
            base = int(ends[e - 1]) if e else 0
            first = int(offsets[e]) if offsets is not None else 0
            times = float(start) + (first + np.arange(int(ends[e]) - base)) / meta['fps']
            for lo, hi in intervals:
                keep[base + times.searchsorted(lo):base + times.searchsorted(hi, 'right')] = False


def prepare_anchors(meta, arrays, settings):
    limit = settings['max_episodes_per_subset'] or None
    lengths = arrays['length'][:limit]
    ends = lengths.cumsum()
    keep = np.ones(int(lengths.sum()), dtype=bool)
    if meta.get('stats_bad_ranges'):
        _exclude_video(keep, meta, arrays, ends, meta['stats_bad_ranges'])

    # Only a natural end can repeat. The final row alone has no next-state target.
    tail = int(meta['action_source'] == 'next_state')
    horizon = int(settings['action_horizon'])
    natural = arrays.get('natural_end')
    for i, (length, end) in enumerate(zip(lengths, ends)):
        base = end - length
        required = 1 if natural is None or natural[i] else horizon
        stop = max(base, end - tail - required + 1)
        keep[stop:end] = False
    # One bit per physical row. The sampler and statistics consume the exact same mask.
    arrays['train_mask'] = np.packbits(keep)
    meta['train_anchors'] = int(keep.sum())


def _source_order(ds, si, ranges, affected):
    from .v00_eef_lerobot import lowdim_paths

    src = ds.sources[si]
    valid = np.ones(src['frames'], dtype=bool)
    start = 0
    for meta in src['subsets']:
        keep = valid[start:start + meta['frames']]
        start += meta['frames']
        if 'train_anchors' in meta:
            with np.load(lowdim_paths(meta, ds.lowdim_dir)[1]) as episodes:
                keep[:] = np.unpackbits(episodes['train_mask'], count=len(keep))
            if keep.sum() != meta['train_anchors']:
                raise ValueError(f"Training mask disagrees with index for {meta['root']}")
            continue
        next_state = meta['action_source'] == 'next_state'
        if not next_state and meta['root'] not in affected:
            continue
        with np.load(lowdim_paths(meta, ds.lowdim_dir)[1]) as episodes:
            ends = episodes['length'][:meta['episodes']].cumsum()
            if ends[-1] != len(keep):
                raise ValueError(f"Episode lengths disagree with index for {meta['root']}")
            if next_state:
                keep[ends - 1] = False
            if meta['root'] in affected:
                _exclude_video(keep, meta, episodes, ends, ranges)
    dtype = np.uint32 if len(valid) <= 2**32 else np.int64
    order = np.flatnonzero(valid).astype(dtype, copy=False)
    np.random.default_rng([ds.seed, si, 1, 1026]).shuffle(order)
    return order


def _prepare(ds, directory=None):
    if directory:
        size = sum(s['frames'] * (4 if s['frames'] <= 2**32 else 8) for s in ds.sources)
        if disk_usage(directory).free < size + 2**30:
            raise OSError(f'Need {size:,} bytes in /dev/shm for frame orders plus 1 GiB headroom')
    reader = ds.video_reader
    roots = {m['root'] for s in ds.sources for m in s['subsets']}
    ranges = {p: rule['ranges'] for p, rule in reader.files.items()
              if p.split('/videos/')[0] in roots and reader.matches(p, rule)}
    if 'stats_weighting' in getattr(ds, 'index', {}).get('settings', {}):
        expected = {p: v for source in ds.sources for m in source['subsets']
                    for p, v in m.get('stats_bad_ranges', {}).items()}
        if expected != ranges:
            raise ValueError('Active video exclusions changed. Recompute weighted statistics.')
    affected = {p.split('/videos/')[0] for p in ranges}

    def prepare(si):
        order = _source_order(ds, si, ranges, affected)
        if not directory:
            return order
        np.save(Path(directory) / f'{si}.npy', order)
        return hashlib.sha256(order).digest()

    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(prepare, range(len(ds.sources))))


def _orders(ds):
    """One shuffled array per source and node. Unlink after all ranks have mapped the files."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return _prepare(ds)
    rank = dist.get_rank()
    local = int(os.environ.get('LOCAL_RANK', rank))
    with TemporaryDirectory(dir='/dev/shm') as directory:
        info = None
        if local == 0:
            try:
                info = directory, _prepare(ds, directory)
            except Exception as exc:
                info = f'Rank {rank} could not build frame orders: {exc!r}'
        nodes = [None] * dist.get_world_size()
        dist.all_gather_object(nodes, info)
        for node in nodes:
            if isinstance(node, str):
                raise RuntimeError(node)
        if any(node and node[1] != nodes[0][1] for node in nodes):
            raise RuntimeError('Frame orders differ across nodes. Check the staged data and video exclusions.')
        root = Path(nodes[rank - local][0])
        orders = [np.load(root / f'{si}.npy', mmap_mode='r') for si in range(len(ds.sources))]
        dist.barrier()
        return orders


@lru_cache(maxsize=256)
def _cycle(seed, si, cycle, size):
    # A coprime stride permutes the existing shuffled array without allocating another copy.
    rng = np.random.default_rng([seed, 1, si, cycle, 82])
    stride = int(rng.integers(1, size))
    while math.gcd(stride, size) != 1:
        stride = int(rng.integers(1, size))
    return stride, int(rng.integers(size))


class WeightedFrameOrder:
    def __init__(self, ds, weights, batch_size):
        self.seed = ds.seed
        self.batch_size = batch_size
        self.orders = _orders(ds)
        self.ends = [list(accumulate(m['frames'] for m in src['subsets'])) for src in ds.sources]
        masses = [Fraction(str(weights[s['name']])) * len(order) for s, order in zip(ds.sources, self.orders)]
        if not sum(masses):
            raise ValueError('No valid frames in positive-weight sources')
        # Cumulative integer quotas avoid drift from rounding each batch independently.
        scale = math.lcm(*(x.denominator for x in masses))
        self.mass = [int(x * scale) for x in masses]
        self.total = sum(self.mass)
        self.epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.start = 0
        self._batch_number = None
        self.length = math.ceil(len(ds) / batch_size) * batch_size

    def _counts(self, n):
        if all(not m or m * self.batch_size >= self.total for m in self.mass):
            cuts = [(n * c + self.total // 2) // self.total for c in accumulate(self.mass)]
            return [b - a for a, b in zip([0] + cuts, cuts)]
        # For sub-one-frame quotas a difference of two rounded cuts may decrease.
        # Split the remaining prefix instead so each source count stays monotone.
        remaining = self.total
        counts = []
        for m in self.mass:
            count = (n * m + remaining // 2) // remaining if m else 0
            counts.append(count)
            n -= count
            remaining -= m
        return counts

    def _batch(self, number):
        start = number * self.batch_size
        before, after = self._counts(start), self._counts(start + self.batch_size)
        labels = np.repeat(np.arange(len(before)), np.subtract(after, before))
        np.random.default_rng([self.seed, 1, number, 710]).shuffle(labels)
        offsets = np.empty(self.batch_size, np.int64)
        for si, (lo, hi) in enumerate(zip(before, after)):
            offsets[labels == si] = np.arange(lo, hi)
        return labels.tolist(), offsets.tolist()

    def location(self, index):
        number, slot = divmod(index, self.batch_size)
        # A worker consumes contiguous slots. Keep only its current batch.
        if number != self._batch_number:
            self._labels, self._offsets = self._batch(number)
            self._batch_number = number
        si = self._labels[slot]
        order = self.orders[si]
        cycle, pos = divmod(self._offsets[slot], len(order))
        if cycle and len(order) > 1:
            stride, shift = _cycle(self.seed, si, cycle, len(order))
            pos = (stride * pos + shift) % len(order)
        return self.source_location(si, pos)

    def source_location(self, si, pos):
        g = int(self.orders[si][pos])
        ends = self.ends[si]
        ji = bisect.bisect_right(ends, g)
        return si, ji, g - (ends[ji - 1] if ji else 0)
