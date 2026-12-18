"""Turn a cleaning index into continuous episodes, preserving original video and task references."""
from pathlib import Path

import numpy as np
import pandas as pd


def index_files(directory):
    root = Path(directory)
    mapping = root / 'source_episode_map.parquet'
    return (root / 'training_index/segments.parquet',
            mapping if mapping.exists() else root / 'final_training_mask.parquet')


def _slices(values, starts, stops):
    """Concatenate variable-length slices in the requested order, including repeated episodes."""
    parts = [values[a:b] for a, b in zip(starts, stops, strict=True)]
    return np.concatenate(parts) if parts else values[:0]


def prepare_segments(source, subsets, work):
    """Resolve the global index once, before distributing subsets to the workers."""
    from starVLA.dataloader.v00_eef_lerobot import lowdim_paths

    path, mapping = index_files(source['segments_dir'])
    if mapping.name == 'source_episode_map.parquet':
        columns = ['global_episode_index', 'local_episode_index', 'source_frames', 'data_path']
        episodes = pd.read_parquet(mapping, columns=columns)
        # InternData's source_id is an alias, so match by relative path.
        episodes['subset'] = episodes.pop('data_path').str.rsplit('/data/', n=1).str[0]
    else:
        episodes = pd.read_parquet(mapping, columns=['episode_index', 'source_frames'])
        episodes['global_episode_index'] = episodes['local_episode_index'] = episodes.pop('episode_index')
        episodes['subset'] = '.'
    episodes.sort_values('global_episode_index', inplace=True, ignore_index=True)
    if not np.array_equal(episodes.global_episode_index, np.arange(len(episodes))):
        raise ValueError(f'Invalid global episode IDs in {mapping}')

    cols = ['episode_index', 'frame_start', 'frame_stop']
    segments = pd.read_parquet(path, columns=cols).sort_values(cols).to_numpy(dtype=np.int64)
    ep, start, stop = segments.T
    if ((ep < 0).any() or (ep >= len(episodes)).any() or (start < 0).any() or (stop <= start).any()
            or (stop > episodes.source_frames.to_numpy()[ep]).any()
            or ((ep[1:] == ep[:-1]) & (start[1:] < stop[:-1])).any()):
        raise ValueError(f'Invalid or overlapping segments in {path}')

    offsets = np.searchsorted(ep, np.arange(len(episodes) + 1))
    by_root = {str(Path(source['path']) / name): rows for name, rows in episodes.groupby('subset')}
    for meta in subsets:
        # Some unmapped subsets already fail the source video check. Never fall back to unfiltered data.
        if meta['root'] not in by_root:
            meta['segments'] = None
            continue
        meta['segments'] = str(lowdim_paths(meta, work)[1])
        rows = by_root[meta['root']].sort_values('local_episode_index')
        ids = rows.global_episode_index.to_numpy()
        left, right = offsets[ids], offsets[ids + 1]
        bounds = _slices(segments[:, 1:], left, right)
        np.savez(meta['segments'], episode_index=rows.local_episode_index, length=rows.source_frames,
                 owner=np.repeat(np.arange(len(rows)), right - left), start=bounds[:, 0], stop=bounds[:, 1])


def compact(data, arrays, path, *, record_end=False):
    """Each span becomes a separate episode, so windows and retries cannot cross a gap."""
    if path is None:
        raise ValueError('Subset missing from the cleaning index')
    with np.load(path) as spans:
        for key in ('episode_index', 'length'):
            if not np.array_equal(arrays[key], spans[key]):
                raise ValueError(f'Cleaning index disagrees with source {key}')
        owner, start, stop = spans['owner'], spans['start'], spans['stop']

    base = (np.cumsum(arrays['length']) - arrays['length'])[owner]
    result = dict(arrays, length=stop - start, frame_offset=start)
    if record_end:
        result['natural_end'] = stop == arrays['length'][owner]
    result['episode_index'] = arrays['episode_index'][owner]
    for i in range(len(arrays['cams'])):
        for field in ('chunk', 'file', 'from'):
            key = f'v{i}_{field}'
            result[key] = arrays[key][owner]
    offsets = arrays['task_offsets']
    first, last = offsets[owner], offsets[owner + 1]
    result['task_offsets'] = np.r_[0, np.cumsum(last - first)]
    result['task_ids'] = _slices(arrays['task_ids'], first, last)
    return _slices(data, base + start, base + stop), result
