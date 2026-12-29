"""Physical row alignment in EEF-only Parquet shards and source selection."""
import numpy as np
import pandas as pd
import pytest

from starVLA.dataloader import v00_eef_lerobot as pim


def _episode(index, start, stop, file):
    return {
        'episode_index': index, 'length': stop - start, 'tasks': [f'task {index}'],
        'dataset_from_index': start, 'dataset_to_index': stop,
        'data/chunk_index': 0, 'data/file_index': file,
        'videos/observation.images.head/chunk_index': 0,
        'videos/observation.images.head/file_index': file,
        'videos/observation.images.head/from_timestamp': start / 10,
    }


def _write_eef(path, rows):
    # No episode_index or frame_index. Each vector identifies its physical row.
    pd.DataFrame({
        pim.field('state', 'right', 'pose'): [[float(i), 0., 0., 1., 0., 0., 0.] for i in rows],
        pim.field('state', 'right', 'gripper'): [i + 10. for i in rows],
        pim.field('action', 'right', 'pose'): [[i + 20., 0., 0., 1., 0., 0., 0.] for i in rows],
        pim.field('action', 'right', 'gripper'): [i + 30. for i in rows],
    }).to_parquet(path, index=False)


@pytest.fixture
def projected(tmp_path):
    # Metadata order, physical order and episode ID order all differ. The
    # one-frame episode must be retained until the cleaning index is applied.
    episodes = pd.DataFrame([
        _episode(20, 5, 7, 1), _episode(30, 0, 2, 0),
        _episode(40, 3, 5, 1), _episode(10, 2, 3, 0),
    ])
    path = tmp_path / 'meta/episodes/episodes.parquet'
    path.parent.mkdir(parents=True)
    episodes.to_parquet(path, index=False)
    _write_eef(tmp_path / 'file-0.parquet', range(3))
    _write_eef(tmp_path / 'file-1.parquet', range(3, 7))
    meta = dict(root=str(tmp_path), video_layout='robocoin', data_path='file-{file_index}.parquet',
                arms=['right'], cameras=dict(head='head', left=None, right=None))
    return meta, episodes, path


def test_projected_rows_follow_episode_ids_across_shards(projected):
    meta, _, _ = projected
    data, arrays = pim.lowdim_arrays(meta, threads=2)
    np.testing.assert_array_equal(arrays['episode_index'], [10, 20, 30, 40])
    np.testing.assert_array_equal(arrays['length'], [1, 2, 2, 2])
    np.testing.assert_array_equal(arrays['v0_file'], [0, 1, 0, 1])
    np.testing.assert_array_equal(arrays['v0_from'], [0.2, 0.5, 0., 0.3])
    assert data.shape == (7, 16)
    order = np.array([2, 5, 6, 0, 1, 3, 4])
    np.testing.assert_array_equal(data[:, [0, 7, 8, 15]], order[:, None] + [0, 10, 20, 30])


@pytest.mark.parametrize('shift', [-1, 1], ids=['overlap', 'gap'])
def test_projected_global_boundaries_must_be_contiguous(projected, shift):
    meta, episodes, path = projected
    episodes.loc[episodes.episode_index == 40, ['dataset_from_index', 'dataset_to_index']] += shift
    episodes.to_parquet(path, index=False)
    with pytest.raises(ValueError, match='non-contiguous episode row boundaries'):
        pim.lowdim_arrays(meta)


def test_projected_length_must_match_boundaries(projected):
    meta, episodes, path = projected
    episodes.loc[episodes.episode_index == 10, 'length'] = 2
    episodes.to_parquet(path, index=False)
    with pytest.raises(ValueError, match='episode length disagrees with row boundaries'):
        pim.lowdim_arrays(meta)


def test_projected_file_ranges_cannot_interleave(projected):
    meta, episodes, path = projected
    # Exchange two equally long episodes. File sizes and global bounds still match.
    swap = episodes.episode_index.isin([30, 40])
    episodes.loc[swap, 'data/file_index'] = 1 - episodes.loc[swap, 'data/file_index']
    episodes.to_parquet(path, index=False)
    with pytest.raises(ValueError, match='non-contiguous EEF row ranges'):
        pim.lowdim_arrays(meta)


@pytest.mark.parametrize('stop', [6, 8], ids=['truncated', 'extra'])
def test_projected_shard_row_count_must_match_metadata(projected, tmp_path, stop):
    meta, _, _ = projected
    _write_eef(tmp_path / 'file-1.parquet', range(3, stop))
    with pytest.raises(ValueError, match='file-1.parquet: EEF file row count'):
        pim.lowdim_arrays(meta, threads=2)


def test_interndata_still_checks_explicit_frame_ids(projected, tmp_path):
    meta, _, _ = projected
    meta['video_layout'] = 'interndata_a1_sim'
    # Physical bounds look valid, but the second frame ID of episode 30 skips a step.
    for file, ids, frames in [(0, [30, 30, 10], [0, 2, 0]), (1, [40, 40, 20, 20], [0, 1, 0, 1])]:
        path = tmp_path / f'file-{file}.parquet'
        rows = pd.read_parquet(path).assign(episode_index=ids, frame_index=frames)
        rows.to_parquet(path, index=False)
    with pytest.raises(ValueError, match='Episode 30 rows missing, split or not contiguous'):
        pim.lowdim_arrays(meta)


def test_exclude_subsets_uses_exact_relative_paths_before_sampling(tmp_path):
    for name in ('left/task', 'right/task'):
        path = tmp_path / name / 'meta/info.json'
        path.parent.mkdir(parents=True)
        path.write_text('{}')
    source = dict(name='robocoin', path=str(tmp_path))
    settings = dict(sources=[source], seed=42, max_subsets_per_source=1)
    original = pim.fingerprint(settings)
    [[selected]] = pim.source_roots(settings)
    source['exclude_subsets'] = [selected.relative_to(tmp_path).as_posix()]
    assert pim.fingerprint(settings) != original
    [[remaining]] = pim.source_roots(settings)
    assert {selected, remaining} == {tmp_path / 'left/task', tmp_path / 'right/task'}

    source['exclude_subsets'] = ['task']
    with pytest.raises(ValueError, match='Unknown excluded subsets in robocoin'):
        pim.source_roots(settings)
    source['exclude_subsets'] = ['left/task', 'right/task']
    with pytest.raises(FileNotFoundError, match='No LeRobot dataset'):
        pim.source_roots(settings)
