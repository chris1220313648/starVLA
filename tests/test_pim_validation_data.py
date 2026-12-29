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


def test_cleaned_segments_keep_original_frames_and_exclude_validation_from_histograms(mixture, tmp_path):
    from starVLA.dataloader.pim_validation import select_validation_samples

    cfg, original = mixture
    source = cfg.sources[1]  # next-state targets cannot cross the end of a retained segment
    held = set(original.sources[1]['subsets'][0]['validation_episodes'])
    cfg.sources = [source]
    cfg.sampling = 'weighted_without_replacement'
    cfg.stats_episodes_per_subset = 'all'
    cfg.stats_quantile_method = 'histogram'
    root = Path(source.path)
    cleaning = tmp_path / 'clean'
    (cleaning / 'training_index').mkdir(parents=True)
    cfg.sources[0].segments_dir = str(cleaning)
    mappings, segments = [], []
    train_frames, validation_frames = set(), set()
    for i in range(48):
        episode, length = 3 * i + 7, 3 + i % 4
        mappings.append(dict(global_episode_index=i, local_episode_index=episode,
                             source_frames=length, data_path='./data/rows.parquet'))
        frames = validation_frames if episode in held else train_frames
        for start, stop in ([(0, 2), (3, length)] if length >= 5 else [(0, length)]):
            segments.append(dict(episode_index=i, frame_start=start, frame_stop=stop))
            frames.update((episode, frame) for frame in range(start, stop - 1))
    pd.DataFrame(mappings).to_parquet(cleaning / 'source_episode_map.parquet')
    pd.DataFrame(segments).to_parquet(cleaning / 'training_index/segments.parquet')
    data = root / 'data/rows.parquet'
    rows = pd.read_parquet(data)
    rows.loc[rows.episode_index.isin(held), pim.field('action', 'right', 'gripper')] = 1e8
    rows.to_parquet(data, index=False)
    index = prepare(cfg, tmp_path / 'histogram', 1)
    train = pim.V00EEFMixture(cfg)
    assert train.stats['action']['max'][19] == 1
    assert index['validation_episode_count'] == len(held)
    assert len(train.frame_order.orders[0]) == len(train_frames)
    samples = [train[i] for i in range(len(train_frames))]
    assert {(s['episode_index'], s['frame_index']) for s in samples} == train_frames
    manifest = select_validation_samples(train, 4096)
    assert len(manifest) == len(validation_frames)
    assert {(episode, frame) for _, _, episode, frame in manifest} == validation_frames
    for ref in manifest:
        sample = train.validation_sample(*ref)
        assert (sample['episode_index'], sample['frame_index']) == ref[2:]
    # A bad timestamp in a later segment must exclude that original frame only.
    ref = next(row for row in manifest if row[3] == 3)
    (video, start), = train.validation_video_segments(*ref[:3])
    stat = video.stat()
    stamp = start + ref[3] / 8
    train.video_reader.files[str(video)] = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns, ranges=[[stamp, stamp]])
    assert set(select_validation_samples(train, 4096)) == set(manifest) - {ref}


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


def test_head_pose_cache_does_not_change_actions_or_apply_frame_offset_twice(mixture, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from starVLA.dataloader.pim_pose import encode_pose_tokens

    cfg, baseline = mixture
    cfg.image_input_mode = 'multi_view'
    cfg.cot_profile = 'camera_pose'
    with pytest.raises(ValueError, match='head_pose_dir'):
        pim.V00EEFMixture(cfg)
    directory = tmp_path / 'ready_v0_0'
    directory.mkdir()
    cfg.sources[0].head_pose_dir = str(directory)
    cfg.data_root_dir = str(tmp_path / 'pose_cache')
    frame_rows = pd.read_parquet(tmp_path / 'absolute/data/rows.parquet')
    n = len(frame_rows)
    poses = [[float(i / 200), 0., 0., 1., 0., 0., 0.] for i in range(n)]
    poses[0] = [None] * 7
    schema = pa.list_(pa.float32(), 7)
    pq.write_table(pa.table({'extrinsics': pa.array(poses, type=schema)}), directory / 'poses.parquet')
    pd.DataFrame([dict(view='head', source_shard='absolute/data/rows.parquet',
                       source_video_key='observation.images.head', merged_file='poses.parquet',
                       start=0, stop=n, rows=n, row_group=0, extrinsics_column='extrinsics')]).to_csv(
                           directory / 'manifest.csv', index=False)
    prepare(cfg, tmp_path / 'pose_work', 1)
    train = pim.V00EEFMixture(cfg)
    sub = train.subset(0, 0)
    # The packed data is indexed by local frame. Only the video reference advances by the offset.
    sub.episodes['frame_offset'] = 10
    ep = sub.meta['validation_episodes'][0]
    expected = baseline.validation_sample(0, 0, ep, 1)
    sample = train.validation_sample(0, 0, ep, 11, include_cot_targets=True)
    row = frame_rows.index[(frame_rows.episode_index == ep) & (frame_rows.frame_index == 1)][0]
    assert sample['cot'] == 'Camera:' + encode_pose_tokens(np.float32(poses[row]))
    assert sample['cot_targets']['poses']['Camera'] == pytest.approx(poses[row])
    for key in ('state', 'action', 'action_mask'):
        np.testing.assert_array_equal(sample[key], expected[key])
    assert np.isnan(sub.lowdim[0, -7:]).all()
    other = train.sources[1]['subsets'][0]['validation_episodes'][0]
    assert train.validation_sample(1, 0, other, 0)['cot'] is None


def test_pim_cot_raw_actions_and_external_sidecar_share_cache(mixture, tmp_path):
    from starVLA.training.trainer_utils.config_tracker import wrap_config

    cfg, baseline = mixture
    cfg.image_input_mode = 'multi_view'
    cfg.cot_profile = 'all'
    mirror = tmp_path / 'annotations'
    cfg.cot_roots = {'next': str(mirror)}
    sub = baseline.sources[1]['subsets'][0]
    episode = sub['validation_episodes'][0]
    path = mirror / 'cot/general/chunk-000' / f'episode_{episode:06d}.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(episode_index=episode, fps=8, training_mask=True,
                                    length=sub['validation_episode_lengths'][0] + 1,
                                    segments=[dict(lo=1, hi=2, caption='Lift the object.')])))
    train = pim.V00EEFMixture(wrap_config(cfg))
    prev = baseline.validation_sample(1, 0, episode, 1)
    row = train.validation_sample(1, 0, episode, 1)
    # next-state pose targets and action grippers use different source rows.
    steps = int(row['action_mask'][:, 0].sum())
    gripper = 'open' if steps % 2 else 'close'
    phrase = f'move forward {100 * steps} cm, {gripper} gripper'
    assert row['cot'] == f'<subtask>Lift the object.</subtask>\n<motion>Left arm: {phrase}. Right arm: {phrase}</motion>'
    assert 'cot' not in prev
    for key in ('state', 'action', 'action_mask'):
        np.testing.assert_array_equal(row[key], prev[key])
    assert row['image_labels'] == ['Picture 1 (Head View): ']
    assert train[0]['cot'].endswith('gripper</motion>')


def test_cot_uses_original_frame_and_does_not_resample_misaligned_data(mixture):
    cfg, baseline = mixture
    cfg.cot_profile = 'general'
    cfg.image_input_mode = 'multi_view'
    cfg.cot_allow_legacy_false_mask = True
    sample = baseline[0]
    episode, frame = sample['episode_index'], sample['frame_index']
    frame += 10
    path = Path(sample['dataset_name']) / 'cot/general/chunk-000' / f'episode_{episode:06d}.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(episode_index=episode, fps=8, training_mask=False, length=20,
                                    segments=[dict(lo=frame, hi=frame + 1, caption='Move.')])))
    train = pim.V00EEFMixture(cfg)
    source = next(i for i, s in enumerate(train.sources) if s['name'] == sample['source'])
    subset = train.subset(source, 0)
    subset.episodes['frame_offset'] = 10
    assert train[0]['cot'] == '<subtask>Move.</subtask>'
    subset.meta['fps'] = 12
    with pytest.raises(pim.CoTAnnotationError, match='timeline'):
        train[0]
    assert train.failures == 0


def test_geometry_manifest_is_held_out_unique_and_returns_unrounded_targets(mixture, tmp_path):
    from starVLA.dataloader.pim_validation import build_pim_validation_dataloader

    cfg, baseline = mixture
    cfg.cot_profile = 'all'
    cfg.image_input_mode = 'multi_view'
    sub = baseline.subset(1, 0)
    ep = sub.episodes.iloc[sub.validation_row(sub.meta['validation_episodes'][0])]
    episode = int(ep['episode_index'])
    folder = Path(cfg.sources[1].path) / 'cot/bbox_point/chunk-000'
    folder.mkdir(parents=True)
    boxes = [[i, i, i, [1.1, 1.2, 3.4, 4.5], [110, 120, 340, 450]] for i in (0, 1, int(ep['length']) - 1)]
    target = dict(arm='right', label='cup', entity='E0', uid='goal')
    pairs = [dict(target, target_index=0, box_index=i, box=b, mode='exact', frames=[b[0]], xyz_m=[[.1, 0., .2]])
             for i, b in enumerate(boxes)]
    pairs[0].update(mode='future', frames=[0, 1, 2], xyz_m=[[1., 0., 0.], [.1, .2, .3], [.4, .5, .6]])
    video = dict(feature='observation.images.head', wh=[10, 10],
                 start=round(ep['videos/observation.images.head/from_timestamp'] * 8))
    record = dict(episode_index=episode, fps=8, length=int(ep['length']), training_mask=True,
                  video=video, targets=[dict(target, boxes=boxes)], pairs=pairs + [pairs[0]])
    (folder / f'episode_{episode:06d}.json').write_text(json.dumps(record))
    train = pim.V00EEFMixture(cfg)
    loader = DataLoader(train, batch_size=2, collate_fn=list)
    config = OmegaConf.create(dict(trainer=dict(eval_cot_generate=True, eval_cot_geometry_per_type=128)))
    rank = SimpleNamespace(process_index=0, num_processes=1)

    def build(main):
        return build_pim_validation_dataloader(config, loader, tmp_path, rank, main_samples=main)

    # Ignore the last frame of this next-state dataset. The repeated pair is one annotation.
    geom = build([])
    assert set(geom.dataset.samples) == {(1, 0, episode, 0), (1, 0, episode, 1)}
    assert geom.dataset.samples == build([]).dataset.samples
    rows = {e['frame_index']: e for batch in geom for e in batch}
    assert rows[0]['cot_targets']['wh'] == [10, 10]
    box, = rows[0]['cot_targets']['boxes']
    assert box['xyxy_px'] == boxes[0][3]
    assert box['geometry'] == [dict(kind='traj', arm='right', frames=[1, 2], xyz_m=pairs[0]['xyz_m'][1:])]
    assert 'cot_targets' not in train.validation_sample(1, 0, episode, 0)
    assert rows[1]['cot_targets']['boxes'][0]['geometry'][0]['kind'] == 'point3d'
    saved = tmp_path / 'validation_geometry_samples.json'
    assert sorted(json.loads(saved.read_text())['modes']) == ['exact', 'future']
    with pytest.raises(ValueError, match='manifest'):
        build([(1, 0, episode, 0)])
    saved.unlink()
    assert build([(1, 0, episode, 0)]).dataset.samples == [(1, 0, episode, 1)]
    saved.unlink()
    assert len(build(geom.dataset.samples).dataset) == 0
