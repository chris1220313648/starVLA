"""Video and annotation mappings for the six-source PIM mixture."""
import json
from pathlib import Path

import pandas as pd
import pytest

from starVLA.dataloader import pim_video_sources as videos
from starVLA.dataloader import v00_eef_lerobot as pim
from starVLA.dataloader.pim_cot import PimCoT


PACKED = 'videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4'
PER_EPISODE = 'videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4'


def subset(path, head='head'):
    path.mkdir(parents=True)
    return dict(root=str(path), video_path=PACKED, fps=10, cameras=dict(head=head, left=None, right=None))


def video_info(root, camera, pattern=PACKED):
    (root / 'meta').mkdir(parents=True)
    (root / 'meta/info.json').write_text(json.dumps(dict(
        video_path=pattern, fps=10, chunks_size=1000, features={f'observation.images.{camera}': {'dtype': 'video'}})))


def episode(camera='head'):
    prefix = f'videos/observation.images.{camera}/'
    return {'episode_index': 1001, 'frame_offset': 3, 'length': 5,
            prefix + 'chunk_index': 2, prefix + 'file_index': 5, prefix + 'from_timestamp': 1.2}


def test_original_packed_layout(tmp_path):
    meta = subset(tmp_path / 'eef')
    assert videos.configure_subset({}, meta) == meta
    assert videos.cot_root(meta) == tmp_path / 'eef'
    assert list(videos.video_segments(meta, episode())) == [
        ('head', tmp_path / 'eef/videos/observation.images.head/chunk-002/file-005.mp4', 1.2),
        ('left', None, 0.0), ('right', None, 0.0)]


@pytest.mark.parametrize(('layout', 'camera'), [
    ('molmoact2', 'top'), ('robocoin', 'cam_front_rgb'), ('interndata_a1_sim', 'head')])
def test_physical_camera_and_metadata_camera(tmp_path, layout, camera):
    source = dict(path=str(tmp_path / 'eef'), video_layout=layout, video_root=str(tmp_path / 'raw'))
    meta = subset(tmp_path / 'eef/task')
    original = tmp_path / 'raw/task'
    video_info(original, camera)
    if layout == 'robocoin':
        (tmp_path / 'eef/task/feature_registry.json').write_text(json.dumps(
            {'observation.images.head': {'source': f'observation.images.{camera}'}}))
    videos.configure_subset(source, meta)
    _, path, offset = next(videos.video_segments(meta, episode()))
    assert path == original / f'videos/observation.images.{camera}/chunk-002/file-005.mp4'
    assert offset == 1.2
    if layout == 'interndata_a1_sim':
        assert videos.cot_root(meta) is None
        return

    label = original / 'cot/bbox/chunk-001/episode_001001.json'
    label.parent.mkdir(parents=True)
    label.write_text(json.dumps(dict(episode_index=1001, fps=10, length=8, training_mask=True,
                                     video=dict(feature=f'observation.images.{camera}', start=12),
                                     targets=[dict(label='cup', boxes=[[3, 0, 0, [], [1, 2, 3, 4]]])])))
    reader = PimCoT('bbox', videos.cot_root(meta))
    meta['arms'] = ['right']
    assert 'cup' in reader.labels(meta, episode(), 3, None, None, None)['cot']
    meta['video_keys']['head'] = 'wrong'
    with pytest.raises(ValueError, match='camera mismatch'):
        reader.labels(meta, episode(), 3, None, None, None)


def test_galbot_preserves_middle_link_for_annotations(tmp_path):
    meta = subset(tmp_path / 'eef/DISK1748/bed')
    original = tmp_path / 'origin/DISK/bed'
    video_info(original, 'head')
    (original / 'videos').symlink_to(tmp_path / 'first_edition/DISK/bed/videos')
    (Path(meta['root']) / 'videos').symlink_to('../../../origin/DISK/bed/videos')
    videos.configure_subset({'video_layout': 'galbot'}, meta)
    assert videos.cot_root(meta) == original
    assert next(videos.video_segments(meta, episode()))[1].is_relative_to(original)


def test_droid_uses_original_episode_and_zero_offset(tmp_path):
    meta = subset(tmp_path / 'eef', head='left')
    source = dict(path=meta['root'], video_layout='droid', video_root=str(tmp_path / 'raw'))
    video_info(tmp_path / 'raw', 'exterior_image_1_left', PER_EPISODE)
    (tmp_path / 'eef/meta/episodes').mkdir(parents=True)
    pd.DataFrame(dict(episode_index=[1001], length=[8])).to_parquet(tmp_path / 'eef/meta/episodes/ep.parquet')
    original = tmp_path / 'raw/meta/episodes.jsonl'
    original.write_text('{"episode_index":1001,"length":8}\n')
    videos.configure_subset(source, meta)
    videos.prepare_source(source, [meta], tmp_path)
    _, path, offset = next(videos.video_segments(meta, episode('left')))
    assert path == tmp_path / 'raw/videos/chunk-001/observation.images.exterior_image_1_left/episode_001001.mp4'
    assert offset == 0.0
    original.write_text('{"episode_index":1001,"length":9}\n')
    with pytest.raises(ValueError, match='lengths'):
        videos.prepare_source(source, [meta], tmp_path)


def test_rh20t_interleaved_configs_and_per_camera_boundaries(tmp_path, monkeypatch):
    source = dict(video_layout='rh20t', path=str(tmp_path / 'eef'), video_root=str(tmp_path / 'raw'))
    rows = []
    for cfg, ids in [('cfg1', [0, 2]), ('cfg2', [1])]:
        root = tmp_path / 'eef' / cfg
        meta = subset(root)
        meta['cameras']['right'] = 'right'
        videos.configure_subset(source, meta)
        rows.append(meta)
        (root / 'provenance').mkdir()
        (root / 'meta/episodes').mkdir(parents=True)
        pd.DataFrame([dict(source_episode_index=i, episode_index=j, source_global_from=i * 5,
                           source_global_to=i * 5 + 5) for j, i in enumerate(ids)]).to_parquet(
            root / 'provenance/episode_index_map.parquet')
        pd.DataFrame([{'episode_index': j, 'length': 5, 'tasks': ['read'], 'data/chunk_index': 0, 'data/file_index': 0,
                       'dataset_from_index': j * 5, 'dataset_to_index': (j + 1) * 5}
                      for j in range(len(ids))]).to_parquet(root / 'meta/episodes/ep.parquet')

    frames = {}
    for camera, lengths in [('head', [5, 10]), ('right', [10, 5])]:
        root = tmp_path / 'raw/videos' / f'observation.images.{camera}' / 'chunk-000'
        root.mkdir(parents=True)
        for i, size in enumerate(lengths):
            path = root / f'file-{i:03d}.mp4'
            path.touch()
            frames[path] = size
    monkeypatch.setattr(pim, '_video_frame_count', lambda path, fps: frames[path])
    videos.prepare_source(source, rows, tmp_path / 'work')
    last = pim.episode_table(rows[0]).iloc[-1]
    head, _, right = list(videos.video_segments(rows[0], last))
    assert head == ('head', tmp_path / 'raw/videos/observation.images.head/chunk-000/file-001.mp4', 0.5)
    assert right == ('right', tmp_path / 'raw/videos/observation.images.right/chunk-000/file-001.mp4', 0.0)
    first, second = list(frames)[:2]
    frames[first], frames[second] = 6, 9
    with pytest.raises(ValueError, match='boundaries'):
        videos.prepare_source(source, rows, tmp_path / 'work')
