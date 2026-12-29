"""Map PIM's v0_0 EEF metadata to separate, unmodified video deliveries."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


_DROID_KEYS = {'left': 'exterior_image_1_left', 'right': 'exterior_image_2_left', 'wrist': 'wrist_image_left'}
_ANNOTATED = {'molmoact2', 'robocoin', 'galbot'}


def _galbot_root(root):
    # Follow just the EEF link. The next link goes from the annotated copy to
    # the original videos, which would lose the sibling cot/ directory.
    link = root / 'videos'
    target = link.readlink()
    if target.is_relative_to('/mnt') and root.is_relative_to('/robot'):
        target = Path('/robot') / target.relative_to('/mnt')
    return Path(os.path.normpath(root / target)).parent


def configure_subset(source, meta):
    """Attach JSON-serializable per-subset video metadata before cache planning."""
    layout = source.get('video_layout')
    if not layout:
        return meta
    if layout not in _ANNOTATED | {'droid', 'interndata_a1_sim', 'rh20t'}:
        raise ValueError(f'Unknown PIM video_layout: {layout}')
    root = Path(meta['root'])
    if layout == 'galbot':
        video_root = _galbot_root(root)
    else:
        video_root = Path(source['video_root'])
        if layout != 'rh20t':
            video_root /= root.relative_to(source['path'])

    # Keep the v3 keys for episode metadata, even when the physical files
    # still use the camera names from before unification.
    keys = {cam: cam for cam in meta['cameras'].values() if cam}
    if layout == 'molmoact2':
        keys['head'] = 'top'
    elif layout == 'robocoin':
        registry = json.loads((root / 'feature_registry.json').read_bytes())
        for cam in keys:
            original = registry[f'observation.images.{cam}']['source']
            keys[cam] = original.removeprefix('observation.images.')
    elif layout == 'droid':
        keys = {cam: _DROID_KEYS[cam] for cam in keys}

    if layout != 'rh20t':
        info = json.loads((video_root / 'meta/info.json').read_bytes())
        if info['fps'] != meta['fps'] or (
                meta.get('expected_frames') and info['total_frames'] != meta['expected_frames']):
            raise ValueError(f'{video_root}: video timeline disagrees with {root}')
        for camera in keys.values():
            if info['features'].get(f'observation.images.{camera}', {}).get('dtype') != 'video':
                raise ValueError(f'{video_root}: missing video feature {camera}')
        meta['video_path'] = info['video_path']
        if layout == 'droid':
            meta['episode_chunk_size'] = int(info['chunks_size'])
    meta.update(video_layout=layout, video_root=str(video_root), video_keys=keys)
    return meta


def cot_root(meta):
    """Default annotation root when the user has not specified cot_roots."""
    layout = meta.get('video_layout')
    if not layout:
        return Path(meta['root'])
    return Path(meta['video_root']) if layout in _ANNOTATED else None


def video_segments(meta, ep):
    """Yield the original episode's MP4 and starting timestamp for each view."""
    from .v00_eef_lerobot import VIEWS

    root = Path(meta.get('video_root', meta['root']))
    keys = meta.get('video_keys', {})
    for view in VIEWS:
        camera = meta['cameras'][view]
        if camera is None:
            yield view, None, 0.0
            continue
        video_key = f'observation.images.{keys.get(camera, camera)}'
        if meta.get('video_layout') == 'droid':
            # Each DROID video starts at the original episode's frame zero.
            # The caller already restores frame_offset for cleaned segments.
            episode = int(ep['episode_index'])
            path = meta['video_path'].format(video_key=video_key, episode_index=episode,
                                             episode_chunk=episode // meta['episode_chunk_size'])
            yield view, root / path, 0.0
        else:
            prefix = f'videos/observation.images.{camera}/'
            path = meta['video_path'].format(video_key=video_key, chunk_index=int(ep[prefix + 'chunk_index']),
                                             file_index=int(ep[prefix + 'file_index']))
            yield view, root / path, float(ep[prefix + 'from_timestamp'])


def _validate_droid(meta):
    from .v00_eef_lerobot import read_episode_meta

    episodes = read_episode_meta(meta['root'], ['episode_index', 'length']).sort_values('episode_index')
    path = Path(meta['video_root']) / 'meta/episodes.jsonl'
    with path.open() as stream:
        records = [json.loads(line) for line in stream]
    actual = sorted((row['episode_index'], row['length']) for row in records)
    if actual != list(episodes.itertuples(index=False, name=None)):
        raise ValueError(f'{path}: DROID video episode IDs or lengths disagree with the EEF data')


def _prepare_rh20t(source, subsets, work_dir):
    """Recover a shared episode table from RH20T's global provenance and MP4 boundaries."""
    from .v00_eef_lerobot import _chunk_file, _video_frame_count, used_cameras

    # The cfg subsets can interleave in a file. Even a limited run needs the
    # full pre-split timeline to locate a single subset's episodes.
    episode_map = 'provenance/episode_index_map.parquet'
    paths = sorted(Path(source['path']).glob(f'cfg*/{episode_map}'))
    columns = ['source_episode_index', 'source_global_from', 'source_global_to']
    table = pd.concat([pd.read_parquet(p, columns=columns) for p in paths], ignore_index=True)
    table.sort_values('source_episode_index', inplace=True)
    starts, ends = table.source_global_from.to_numpy(), table.source_global_to.to_numpy()
    if (not len(starts) or table.source_episode_index.duplicated().any() or starts[0] != 0
            or (ends <= starts).any() or not np.array_equal(starts[1:], ends[:-1])):
        raise ValueError('RH20T global episode map has gaps, overlaps, or duplicate IDs')
    backup = pd.DataFrame(dict(episode_index=table.source_episode_index.to_numpy(),
                               length=ends - starts, dataset_from_index=starts))
    root = Path(source['video_root']) / 'videos'
    fps = subsets[0]['fps']
    if any(m['fps'] != fps for m in subsets):
        raise ValueError('RH20T subsets have inconsistent frame rates')
    cameras = sorted({camera for meta in subsets for camera in used_cameras(meta)})
    for camera in cameras:
        key = f'observation.images.{camera}'
        paths = sorted((root / key).glob('chunk-*/file-*.mp4'), key=_chunk_file)
        with ThreadPoolExecutor(max_workers=6) as pool:
            counts = np.array(list(pool.map(lambda p: _video_frame_count(p, fps), paths)), dtype=np.int64)
        bounds = np.cumsum(counts)
        if not paths or (counts <= 0).any() or bounds[-1] != ends[-1] or not np.isin(bounds, ends).all():
            raise ValueError(f'{root}: RH20T {key} files disagree with episode boundaries')
        which = np.searchsorted(bounds, starts, side='right')
        chunks, files = np.array([_chunk_file(path) for path in paths]).T
        backup[f'videos/{key}/chunk_index'] = chunks[which]
        backup[f'videos/{key}/file_index'] = files[which]
        backup[f'videos/{key}/from_timestamp'] = (starts - (bounds - counts)[which]) / fps

    directory = Path(work_dir).resolve() / 'rh20t_video_episodes'
    directory.mkdir(parents=True, exist_ok=True)
    backup.to_parquet(directory / 'episodes.parquet', index=False)
    for meta in subsets:
        meta['episode_source'] = dict(backup_episodes=str(directory), episode_map=episode_map,
                                      video_keys={cam: cam for cam in cameras})


def prepare_source(source, subsets, work_dir):
    """Prepare metadata shared by the workers that extract the EEF arrays."""
    layout = source.get('video_layout')
    if layout == 'rh20t':
        _prepare_rh20t(source, subsets, work_dir)
    elif layout == 'droid':
        for meta in subsets:
            _validate_droid(meta)
