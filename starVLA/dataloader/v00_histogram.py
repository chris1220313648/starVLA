"""Streaming per-arm moments and frame-weighted quantiles for EEF pretraining.

An active worker owns two dense histograms, independent of the number of
episodes. Only occupied bins are returned, then merged and discarded by the
parent. The node pickle stores one aggregate per key, never one per subset.
"""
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
