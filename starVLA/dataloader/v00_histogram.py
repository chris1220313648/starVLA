"""Streaming per-arm moments and frame-weighted quantiles for EEF pretraining.

An active worker owns two dense histograms, independent of the number of
episodes. Only occupied bins are returned, then merged and discarded by the
parent. The node pickle stores one aggregate per key, never one per subset.
"""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

_SHIFT = 23 - 9  # retain sign, all 8 exponent bits and 9 fraction bits
_ZERO = 1 << 17
_BINS = 2 * _ZERO
_MAX = 0x7f7fffff >> _SHIFT


def bin_ids(values):
    """Order-preserving float32 bins. Both signs of zero share a dedicated bin."""
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError('Non-finite or out-of-range value in EEF histogram')
    bits = values.view(np.uint32)
    magnitude = bits & 0x7fffffff
    rounded = (magnitude + (1 << (_SHIFT - 1))) >> _SHIFT
    # Keep tiny subnormals distinct from zero and avoid rounding up to infinity.
    np.clip(rounded, 1, _MAX, out=rounded)
    rounded[magnitude == 0] = 0
    return np.where(bits >> 31, _ZERO - rounded, _ZERO + rounded)


def bin_values(ids):
    offset = np.asarray(ids, dtype=np.int32) - _ZERO
    magnitude = (np.abs(offset).astype(np.uint32) << _SHIFT).view(np.float32)
    return np.where(offset < 0, -magnitude, magnitude)


class StreamingStats:
    def __init__(self, present):
        self.present = np.asarray(present, dtype=bool)
        self.active = np.flatnonzero(self.present)
        dim = len(self.present)
        self.hist = np.zeros((dim, _BINS), dtype=np.int64)
        self.lo, self.hi = np.full(dim, np.inf), np.full(dim, -np.inf)
        self.total, self.squares = np.zeros(dim), np.zeros(dim)
        self.count = 0

    def update(self, values):
        if not len(values):
            return
        self.count += len(values)
        self.lo = np.minimum(self.lo, values.min(axis=0))
        self.hi = np.maximum(self.hi, values.max(axis=0))
        self.total += values.sum(axis=0, dtype=np.float64)
        self.squares += np.einsum('ij,ij->j', values, values, dtype=np.float64)
        # Bin one column at a time to avoid copying the full action block.
        for d in self.active:
            np.add.at(self.hist[d], bin_ids(values[:, d]), 1)

    def finish(self, key, weight=1.0):
        """Return moments and occupied bins, with the same weight for every row in this shard."""
        if self.count <= 0 or weight <= 0:
            raise ValueError(f'No valid {key} rows in EEF subset')
        moment = (key, self.present, self.lo, self.hi, self.total, self.squares, self.count)
        ids = np.flatnonzero(self.hist).astype(np.uint32)
        mass = self.hist.ravel()[ids] * weight
        return moment, (ids, mass)


@lru_cache(maxsize=1)
def window_kernel():
    """Compile on the preparation host only. No compiler is needed by training."""
    with tempfile.TemporaryDirectory(prefix='pim-stats-') as tmp:
        so = Path(tmp) / 'windows.so'
        subprocess.run(['g++', '-O3', '-std=c++17', '-ffp-contract=off', '-fPIC', '-shared',
                        str(Path(__file__).with_suffix('.cpp')), '-o', str(so)], check=True)
        fn = ctypes.CDLL(str(so)).accumulate_windows
        f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
        fn.argtypes = [ctypes.c_int] * 4 + [ctypes.c_bool] + [f64] * 4 + [i32, f64, f64]
        fn.restype = ctypes.c_int
        return fn


def _accumulate(state, action, spans, present, hist, moments, horizon, *, delta=True):
    n, dim = len(spans), present.size
    if (n > 50_000_000 or dim not in (14, 20) or state.shape != (n, dim) or action.shape != (n, dim)
            or spans.shape != (n,) or present.shape != (dim,)
            or hist.shape != (dim, _BINS) or moments.shape != (4, dim)
            or not hist.flags.writeable or not moments.flags.writeable):
        raise ValueError('Unexpected PIM statistics block dimensions')
    # Convert each absolute rotation just once per block, even for overlapping windows.
    if dim == 14:
        from scipy.spatial.transform import Rotation
        def prepare(rv):
            return Rotation.from_rotvec(rv).as_quat()
    else:
        from .v00_eef_lerobot import rot6d_to_matrix as prepare
    width = dim // 2
    for off in (0, width):
        if not present[off]:
            continue
        sr, ar = state, action  # Rotation buffers are unused for absolute targets.
        if delta:
            sr = prepare(state[:, off + 3:off + width - 1])
            ar = prepare(action[:, off + 3:off + width - 1])
        if window_kernel()(n, off, horizon, dim, delta, state, action, sr, ar, spans, hist, moments):
            raise ValueError('Invalid PIM window length or non-finite target')


def training_anchor_stats(meta, lowdim_dir, settings, first=0, stop=None):
    """Compute each pose once. Each active dimension shares one anchor's mass over all H targets."""
    from .v00_eef_lerobot import ROTVEC_DIM, Subset, eef_dim, lowdim_paths
    npy_path, npz_path = lowdim_paths(meta, lowdim_dir)
    with np.load(npz_path) as z:
        lengths = z['length'][:settings['max_episodes_per_subset'] or None]
        ends = lengths.cumsum()
        stop = len(ends) if stop is None else stop
        if not 0 <= first < stop <= len(ends):
            raise ValueError('Invalid PIM episode interval')
        start = int(ends[first] - lengths[first])
        end = int(ends[stop - 1])
        bits = z['train_mask'][start // 8:(end + 7) // 8]
        keep = np.unpackbits(bits, count=end - start + start % 8)[start % 8:].view(bool)
        layout = dict(zip(z['columns'].tolist(), zip(np.r_[0, z['widths'].cumsum()[:-1]], z['widths'])))
    if not keep.any():
        return end - start, stop - first, [], {}
    horizon = int(settings['action_horizon'])
    if not 1 <= horizon <= 4096:
        raise ValueError('Invalid PIM horizon')
    # The final row cannot be a next-state reference.
    tail = int(meta['action_source'] == 'next_state')
    weight = float(meta['stats_weight'])
    subset = Subset.__new__(Subset)
    subset.meta = meta
    dim = eef_dim(settings)
    subset.rotvec = dim == ROTVEC_DIM
    raw = np.load(npy_path, mmap_mode='r')
    hist = np.zeros((dim, _BINS), np.float64)
    moments = np.zeros((4, dim), np.float64)
    moments[0], moments[1] = np.inf, -np.inf
    states = None
    i = first
    while i < stop:
        base = int(ends[i] - lengths[i])
        j = min(stop, max(i + 1, int(ends.searchsorted(base + 65536, side='right'))))
        last = int(ends[j - 1])
        block = raw[base:last]
        active = keep[base-start:last-start]
        # At segment boundaries a next-state target may read a neighbour into
        # a scratch row. Spans below prevent that row from being supervised.
        def get(name, at):
            off, width = layout[name]
            return block[at, off:off+width]
        state, action, _, present = subset._vectors(len(block), get, 0, len(block))
        if states is None:
            states = StreamingStats(present)
        states.update(state[active])
        remaining = np.repeat(ends[i:j], lengths[i:j]) - np.arange(base, last) - tail
        spans = np.where(active, np.minimum(remaining, horizon), 0).astype(np.int32)
        _accumulate(state, action, spans, present, hist, moments, horizon,
                    delta=settings['action_representation'] == 'state_rel_so3')
        i = j
    n = int(keep.sum())
    if states.count != n or not np.allclose(hist.sum(axis=1), n * present, rtol=1e-8):
        raise ValueError(f'PIM anchor/statistics mismatch in {meta["root"]}')
    sm, sb = states.finish('state', weight)
    am = ('action', present, *moments, n)
    ids = np.flatnonzero(hist).astype(np.uint32)
    return end - start, stop - first, [sm, am], dict(state=sb, action=(ids, hist.ravel()[ids] * weight))


def empty_histograms(dim):
    return {key: np.zeros((dim, _BINS), dtype=np.float64) for key in ('state', 'action')}


def merge_sparse(histograms, samples):
    for key, (ids, mass) in samples.items():
        # A worker emits unique bin ids, so indexed addition is safe.
        histograms[key].ravel()[ids] += mass


def quantiles(histogram, lo, hi):
    """Inverse weighted CDF at 1% and 99% using the nearest represented value."""
    answer = np.empty((2, len(histogram)))
    for d, row in enumerate(histogram):
        cdf = np.cumsum(row)
        if not np.isfinite(cdf[-1]) or cdf[-1] <= 0:
            raise ValueError(f'No finite histogram mass for EEF dimension {d}')
        idx = np.searchsorted(cdf, cdf[-1] * np.array([0.01, 0.99]))
        answer[:, d] = np.clip(bin_values(idx).astype(np.float64), lo[d], hi[d])
    return answer


def _plot_bins(row, lo, hi, q01, q99):
    """Re-bin occupied float centers in value space. Keep the full mass as the denominator."""
    ids = np.flatnonzero(row)
    values = np.clip(bin_values(ids).astype(np.float64), lo, hi)
    weights = row[ids]
    total = weights.sum()
    if not 0 < total < np.inf:
        raise ValueError('Expected positive finite histogram mass')
    span = q99 - q01
    if span > 0 and hi - lo > 2 * span:
        # A single corrupt pose can put the extrema more than 30 orders of magnitude apart.
        lo, hi = max(lo, q01 - .2 * span), min(hi, q99 + .2 * span)
    if lo == hi:
        pad = max(1e-3, abs(lo) * .05)
        lo, hi = lo - pad, hi + pad
    counts, edges = np.histogram(values, bins=100, range=(lo, hi), weights=weights)
    outside = weights[(values < lo) | (values > hi)].sum()
    return counts * (100 / total), edges, 100 * outside / total


def plot_distributions(histograms, stats, representation, output_dir):
    """Render the same per-arm, frame-weighted distributions used for EEF quantiles."""
    from matplotlib.figure import Figure

    if len(histograms['state']) == 14:
        fields = ('X', 'Y', 'Z', 'Rx (rad)', 'Ry (rad)', 'Rz (rad)', 'Gripper')
        grid, size = (2, 7), (27, 8)
    else:
        fields = ('X', 'Y', 'Z', 'R11', 'R21', 'R31', 'R12', 'R22', 'R32', 'Gripper')
        grid, size = (4, 5), (19, 13)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir) as tmp:
        for key in ('state', 'action'):
            fig = Figure(figsize=size, facecolor='white')
            axes = fig.subplots(*grid).ravel()
            fig.subplots_adjust(left=.05, right=.985, bottom=.068, top=.87, wspace=.28, hspace=.91)
            fig.text(.05, .949, f'{key.capitalize()} distribution', fontsize=23, weight='bold', color='#172b44')
            mode = representation if key == 'action' else 'absolute'
            fig.text(.05, .918, f'{mode}   /   {stats["num_transitions"]:,} frames   /   '
                     '100 bins   /   share of valid frame weight per dimension (%) before normalization',
                     fontsize=11, color='#455971')
            for d, (ax, row) in enumerate(zip(axes, histograms[key], strict=True)):
                lo, hi, mean, q01, q99 = (stats[key][name][d] for name in ('min', 'max', 'mean', 'q01', 'q99'))
                mass, edges, outside = _plot_bins(row, lo, hi, q01, q99)
                arm, color = ('Left', '#2475af') if d < len(fields) else ('Right', '#008572')
                ax.stairs(mass, edges, fill=True, color=color, alpha=.83)
                ax.set_xlim(edges[0], edges[-1])
                ax.axvline(mean, color='#bd3d38', lw=1.5, label='Mean')
                ax.axvline(q01, color='#d68b00', lw=1.5, ls='--', label='Q01')
                ax.axvline(q99, color='#7639ad', lw=1.5, ls='--', label='Q99')
                ax.set_title(f'{d:02}   {arm}  /  {fields[d % len(fields)]}', loc='left', fontsize=12, weight='bold', color=color)
                arrow = '← ' if mean < edges[0] else '→ ' if mean > edges[-1] else ''
                ax.set_title(f'{arrow}mean {mean:.3g}', loc='right', fontsize=9, color='#bd3d38')
                detail = f'min {lo:.3g}    max {hi:.3g}'
                if outside:
                    detail += f'    {outside:.2g}% outside'
                ax.set_xlabel(f'Q01 {q01:.3g}    Q99 {q99:.3g}\n{detail}', fontsize=9, color='#455971')
                ax.locator_params(axis='both', nbins=5)
                ax.tick_params(labelsize=9, colors='#455971', length=0, pad=5)
                ax.spines[:].set_visible(False)
                ax.set_axisbelow(True)
                ax.grid(axis='y', color='#e2e8ef')
            fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right', bbox_to_anchor=(.985, .985),
                       ncol=3, frameon=False, fontsize=12)
            fig.savefig(Path(tmp) / f'{key}_distribution.png', dpi=160)
            fig.clear()
        for path in Path(tmp).glob('*.png'):
            path.replace(output_dir / path.name)
            print(f'[stats] Wrote {output_dir / path.name}', flush=True)
