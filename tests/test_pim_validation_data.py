import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from starVLA.dataloader import v00_eef_lerobot as pim


def write_source(root, *, next_state):
    """A real LeRobot parquet source with sparse episode IDs and unequal trajectory lengths."""
    episodes, rows = [], []
    video = root / 'videos/head.mp4'
    video.parent.mkdir(parents=True)
    video.touch()  # Only the video decoder is stubbed; offsets, validity and metadata are real.
    video_key = 'videos/observation.images.head/'
    pose = {'names': ['x', 'y', 'z', 'rx', 'ry', 'rz'], 'shape': [6]}
    delta = {'names': ['delta_' + name for name in pose['names']], 'shape': [6]}
    features = {'observation.images.head': {'dtype': 'video'}}
    for arm in pim.ARMS:
        for kind in ('state', 'action'):
            features[pim.field(kind, arm, 'pose')] = delta if next_state and kind == 'action' else pose
            features[pim.field(kind, arm, 'gripper')] = {'shape': [1]}
    for i in range(48):
        episode, length = 3 * i + 7, 3 + i % 4
        start = len(rows) / 8
        episodes.append({'episode_index': episode, 'length': length, 'tasks': [f'episode {episode}'],
                         'data/chunk_index': 0, 'data/file_index': 0, video_key + 'chunk_index': 0,
                         video_key + 'file_index': 0, video_key + 'from_timestamp': start})
        for frame in range(length):
            row = {'episode_index': episode, 'frame_index': frame}
            for arm in pim.ARMS:
                for kind in ('state', 'action'):
                    row[pim.field(kind, arm, 'pose')] = [float(episode + frame), 0., 0., 0., 0., 0.]
                    row[pim.field(kind, arm, 'gripper')] = float(frame % 2)
            rows.append(row)
    (root / 'meta/episodes').mkdir(parents=True)
    (root / 'data').mkdir()
    (root / 'meta/info.json').write_text(json.dumps(dict(
        features=features, fps=8, data_path='data/rows.parquet', video_path='videos/head.mp4')))
    pd.DataFrame(episodes).to_parquet(root / 'meta/episodes/episodes.parquet')
    pd.DataFrame(rows).to_parquet(root / 'data/rows.parquet')


def prepare(cfg, work, shards):
    pim.plan(cfg, work, workers=1)
    for rank in range(shards):
        pim.build(cfg.data_root_dir, work, rank, shards, workers=1, threads=1)
    pim.finalize(cfg.data_root_dir, work, shards)
    return json.loads((Path(cfg.data_root_dir) / 'index.json').read_text())


@pytest.fixture
def mixture(tmp_path, monkeypatch):
    sources = []
    for name, weight in [('absolute', 3), ('next', 1)]:
        root = tmp_path / name
        write_source(root, next_state=name == 'next')
        sources.append(dict(name=name, path=str(root), weight=weight))
    cfg = OmegaConf.create(dict(
        sources=sources, validation_fraction=0.25, seed=42, action_horizon=4,
        action_representation='state_rel_so3', stats_episodes_per_subset=100,
        data_root_dir=str(tmp_path / 'cache'), num_workers=0, per_device_batch_size=2))
    prepare(cfg, tmp_path / 'work', 2)
    monkeypatch.setattr(pim, 'decode_frame', lambda path, timestamp: np.zeros((8, 8, 3), dtype=np.uint8))
    return cfg, pim.V00EEFMixture(cfg)


def test_episode_split_offsets_and_training_statistics(mixture, tmp_path):
    cfg, train = mixture
    stats_path = Path(cfg.data_root_dir) / 'dataset_statistics.json'
    stats_before = stats_path.read_bytes()
    original_index = train.index
    held_out = {}
    for si, source in enumerate(original_index['sources']):
        meta = source['subsets'][0]
        ids = meta['validation_episodes']
        held_out[source['name']] = set(ids)
        assert 0 < len(ids) < 48 and meta['episodes'] + len(ids) == 48
        for episode, length in zip(ids, meta['validation_episode_lengths'], strict=True):
            frame = length - 1
            sample = train.validation_sample(si, 0, episode, frame)
            assert (sample['episode_index'], sample['frame_index'], sample['lang']) == (episode, frame, f'episode {episode}')
            expected = np.zeros(20)
            expected[0] = expected[10] = episode + frame
            np.testing.assert_allclose(sample['state'][0, 0], pim.normalize(expected, train.stats['state'])[0])
            assert sample['action_mask'][:, 0].tolist() == [True, False, False, False]
            if source['name'] == 'next':
                assert length == 2 + ((episode - 7) // 3) % 4
    for idx in range(40):
        sample = train[idx]
        assert sample['episode_index'] not in held_out[sample['source']]

    # A held-out outlier must not change any saved normalization statistic after a rebuild.
    for source in cfg.sources:
        path = Path(source.path) / 'data/rows.parquet'
        rows = pd.read_parquet(path)
        held = rows.episode_index.isin(held_out[source.name])
        rows.loc[held, pim.field('action', 'right', 'gripper')] = 1e8
        rows.to_parquet(path, index=False)
    rebuilt = prepare(cfg, tmp_path / 'work', 1)
    assert rebuilt == original_index
    assert stats_path.read_bytes() == stats_before
    cfg.validation_fraction = 0.1
    with pytest.raises(ValueError, match='settings|fingerprint|relaunch'):
        pim.V00EEFMixture(cfg)


def test_manifest_is_weighted_unique_and_omits_bad_video_frames(mixture):
    from starVLA.dataloader.pim_validation import select_validation_samples

    _, train = mixture
    count = 12
    sample = select_validation_samples(train, count)
    assert sample == select_validation_samples(train, count)
    assert len(set(map(tuple, sample))) == len(sample) == count
    assert abs(sum(ref[0] == 0 for ref in sample) - count * train.source_p[0]) <= 1
    # Mark the first frame of a held-out episode as bad for this precise video version.
    si, ji, episode, _ = sample[0]
    (video, start), = train.validation_video_segments(si, ji, episode)
    stat = video.stat()
    train.video_reader.files[str(video)] = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns, ranges=[[start, start]])
    all_valid = select_validation_samples(train, 4096)
    assert len(set(map(tuple, all_valid))) == len(all_valid) == train.index['validation_frames'] - 1
    assert (si, ji, episode, 0) not in set(map(tuple, all_valid))
    train.video_reader.files[str(video)]['mtime_ns'] -= 1
    assert len(select_validation_samples(train, 4096)) == train.index['validation_frames']


def test_exhausted_sources_fill_from_enabled_validation_only_data():
    from starVLA.dataloader.pim_validation import select_validation_samples

    sources = [dict(subsets=[dict(root=f'/source/{i}', validation_episodes=[7],
                                 validation_episode_lengths=[length])]) for i, length in enumerate([2, 3, 5])]
    mixture = SimpleNamespace(sources=sources, seed=42, video_reader=SimpleNamespace(files={}),
                              source_p=[1., 0., 0.], source_weights=[1., 1., 0.])
    assert [si for si, *_ in select_validation_samples(mixture, 1)] == [0]
    assert sorted(si for si, *_ in select_validation_samples(mixture, 4096)) == [0, 0, 1, 1, 1]


def test_manifest_loader_shards_without_padding_and_reuses_saved_rows(mixture, tmp_path):
    from starVLA.dataloader import build_pim_validation_dataloader

    data_cfg, train = mixture
    cfg = OmegaConf.create(dict(datasets=dict(vla_data=data_cfg), trainer=dict(eval_num_samples=7)))
    raw_loader = DataLoader(train, batch_size=2, collate_fn=list)
    run = tmp_path / 'run'
    run.mkdir()
    indices = []
    for rank in (0, 1, 2):
        accelerator = SimpleNamespace(process_index=rank, num_processes=3, is_main_process=rank == 0,
                                      wait_for_everyone=lambda: None)
        loader = build_pim_validation_dataloader(cfg, raw_loader, run, accelerator)
        rows = [sample['validation_index'] for batch in loader for sample in batch]
        assert len(loader.dataset) == 7
        assert rows == list(range(rank, 7, 3))
        indices.extend(rows)
    assert sorted(indices) == list(range(7))
    assert (run / 'validation_samples.json').is_file()
