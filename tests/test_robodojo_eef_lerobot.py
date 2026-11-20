"""Native action semantics, camera timing and launch integration for RoboDojo."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from examples.simBenchmarks.RoboDojo.train_files.robodojo_eef_lerobot_dataset import convert_ee16, get_vla_dataset, prepare
from examples.simBenchmarks.Robotwin.robotwin_eef import ROTATION_DIMS, to_ee16, unnormalize
from examples.simBenchmarks.Robotwin.train_files import groundingpi_robotwin as runner
from examples.simBenchmarks.Robotwin.train_files.robotwin_eef_lerobot_dataset import CAMERAS

CONFIG = Path(__file__).resolve().parents[1] / 'examples/simBenchmarks/RoboDojo/train_files/groundingpipi05_eef_history5_stride40_causal.yaml'


@pytest.fixture
def source(tmp_path):
    root, cache = tmp_path/'source', tmp_path/'cache'
    (root/'meta/episodes/chunk-000').mkdir(parents=True)
    (root/'data/chunk-000').mkdir(parents=True)
    names = [f'{arm}_{name}' for arm in ('l', 'r') for name in ('x', 'y', 'z', 'w', 'wx', 'wy', 'wz', 'g')]
    info = dict(codebase_version='v3.0', fps=25, total_episodes=2, total_tasks=2, total_frames=133,
                features={k: dict(shape=[16], names=[names]) for k in ('observation.state', 'action')},
                data_path='data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet',
                video_path='videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4')
    (root/'meta/info.json').write_text(json.dumps(info))
    pd.DataFrame({'task_index': [7, 3]}, index=['first task', 'second task']).to_parquet(root/'meta/tasks.parquet')
    metadata, rows, offset = [], [], 0
    for eid, n, task, instruction in [(0, 130, 7, 'first task'), (1, 3, 3, 'second task')]:
        ep = dict(episode_index=eid, length=n, tasks=[instruction], dataset_from_index=offset,
                  dataset_to_index=offset+n, **{'data/chunk_index':0, 'data/file_index':0})
        for c, cam in enumerate(CAMERAS):
            prefix = 'videos/observation.images.'+cam
            start = eid*100+c*10
            frames = n-1 if eid == 1 and c == 1 else n
            ep.update({prefix+'/chunk_index':0, prefix+'/file_index':0, prefix+'/from_timestamp':start,
                       prefix+'/to_timestamp':start+frames/25})
            path = root/info['video_path'].format(video_key='observation.images.'+cam, chunk_index=0, file_index=0)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        metadata.append(ep)
        for frame in range(n):
            state = np.array([frame/100, .2, .3, np.sqrt(.5), 0, 0, np.sqrt(.5), frame % 2,
                              .4, frame/100, .6, 1, 0, 0, 0, 1], dtype=np.float32)
            action = state.copy()
            action[[0, 9]] += .123  # Deliberately differs from next measured state.
            rows.append(dict(episode_index=eid, frame_index=frame, index=offset+frame, timestamp=frame/25,
                             task_index=task, **{'observation.state':state, 'action':action}))
        offset += n
    pd.DataFrame(metadata).to_parquet(root/'meta/episodes/chunk-000/file-000.parquet', index=False)
    pd.DataFrame(rows).to_parquet(root/'data/chunk-000/file-000.parquet', index=False)
    return root, cache


def data_config(cache):
    cfg = OmegaConf.load(CONFIG)
    cfg.datasets.vla_data.data_root_dir = str(cache)
    cfg.datasets.vla_data.color_jitter = 0
    cfg.datasets.vla_data.filter_static_segments = False
    cfg.datasets.vla_data.num_workers = 0
    return cfg


def test_native_targets_full_length_geometry_and_source_preservation(source):
    root, cache = source
    before = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
    index = prepare(root, cache)
    assert prepare(root, cache) == index
    assert index['total_samples'] == index['total_frames'] == 133
    dataset = get_vla_dataset(data_config(cache).datasets.vla_data, training=False)
    assert len(dataset) == 133 and dataset.stats_key == 'robodojo_eef'
    _, frame, states, actions = dataset._window(10)
    raw = pd.read_parquet(root/'data/chunk-000/file-000.parquet').iloc[10]
    np.testing.assert_allclose(to_ee16(actions[frame], quaternion_order='wxyz'), raw.action, atol=1e-6)
    assert not np.allclose(actions[frame], states[frame+1])
    stats = dataset.stats['robodojo_eef']
    assert np.array_equal(np.array(stats['action']['min'])[ROTATION_DIMS], [-1]*12)
    assert np.array_equal(np.array(stats['action']['max'])[ROTATION_DIMS], [1]*12)
    assert {p: p.read_bytes() for p in before} == before
    with pytest.raises(ValueError, match='separate'):
        prepare(root, root/'cache')
    (root/'meta/info.json').write_text((root/'meta/info.json').read_text()+' ')
    with pytest.raises(ValueError, match='changed'):
        prepare(root, cache)


def test_history_camera_offsets_short_video_and_action_tail(source, monkeypatch):
    root, cache = source
    prepare(root, cache)
    import starVLA.dataloader.gr00t_lerobot.video as video
    calls = []

    def decode(path, timestamps, **kwargs):
        calls.append((path, timestamps))
        c = next(i for i, cam in enumerate(CAMERAS) if cam in path)
        return np.full((len(timestamps), 24, 32, 3), 30+c*50, np.uint8)

    monkeypatch.setattr(video, 'get_frames_by_timestamps', decode)
    dataset = get_vla_dataset(data_config(cache).datasets.vla_data, training=False)
    row = dataset[120]
    assert len(row['image']) == 5 and all(im.size == (320,384) for im in row['image'])
    for c, (_, timestamps) in enumerate(calls):
        np.testing.assert_allclose(timestamps, c*10+np.array([0, 40, 80, 120])/25)
    image = np.asarray(row['image'][-1])
    assert [image[0,0,0], image[300,0,0], image[300,200,0]] == [30,80,130]
    calls.clear()
    tail = dataset[132]
    assert tail['lang'] == 'second task' and tail['frame_index'] == 2
    assert tail['action_mask'].tolist() == [True]+[False]*31
    for c, (_, timestamps) in enumerate(calls):
        np.testing.assert_allclose(timestamps, [100+c*10, 100+c*10+(1 if c == 1 else 2)/25])
    expected = pd.read_parquet(root/'data/chunk-000/file-000.parquet').iloc[-1].action
    actual = unnormalize(tail['action'], dataset.stats['robodojo_eef']['action'])
    np.testing.assert_allclose(actual, np.tile(convert_ee16([expected]), (32,1)), atol=1e-6)


@pytest.mark.parametrize('corruption', ['quaternion', 'nonfinite', 'timestamp', 'task'])
def test_invalid_source_is_rejected(source, corruption):
    root, cache = source
    path = root/'data/chunk-000/file-000.parquet'
    frame = pd.read_parquet(path)
    if corruption in ('quaternion', 'nonfinite'):
        value = frame.iloc[0].action.copy()
        value[3:7] = 0 if corruption == 'quaternion' else np.nan
        frame.at[0, 'action'] = value
    else:
        frame.at[0, 'timestamp' if corruption == 'timestamp' else 'task_index'] = 999
    frame.to_parquet(path, index=False)
    with pytest.raises((ValueError, AssertionError)):
        prepare(root, cache)
    assert not (cache/'index.json').exists()


def test_training_registry_and_preprocessed_history(source, monkeypatch, tmp_path):
    root, cache = source
    prepare(root, cache)
    import starVLA.dataloader.gr00t_lerobot.video as video
    from starVLA.dataloader import build_dataloader
    from transformers import AutoProcessor

    monkeypatch.setattr(video, 'get_frames_by_timestamps', lambda path, timestamps, **kw:
                        np.zeros((len(timestamps), 24, 32, 3), np.uint8))
    processor = SimpleNamespace(image_processor=lambda **kw: dict(pixel_values=torch.zeros(5,12), image_grid_thw=torch.ones(5,3,dtype=torch.long)))
    monkeypatch.setattr(AutoProcessor, 'from_pretrained', lambda *a, **kw: processor)
    args = SimpleNamespace(dataset_kind='robodojo', framework='pi05_eef', config_yaml=CONFIG, model=tmp_path/'model',
                           raw_data=root, dataset_root=root, data_root=cache, batch_size=2, workers=0,
                           output=tmp_path, steps=96680, with_cot=False, cot_loss_weight=1., image_input_mode='composite')
    cfg = runner.config(args)
    cfg.output_dir = str(tmp_path)
    assert cfg.datasets.vla_data.dataset_py == 'robodojo_eef_lerobot'
    assert cfg.datasets.vla_data.fps == 25 and cfg.datasets.vla_data.history_stride == 40
    assert cfg.framework.action_model.action_horizon == 32
    loader = build_dataloader(cfg, dataset_py=cfg.datasets.vla_data.dataset_py)
    batch = next(iter(loader))
    assert len(batch) == 2 and all('pixel_values' in row and 'image' not in row for row in batch)
    assert isinstance(loader.sampler, torch.utils.data.RandomSampler)
    assert set(json.loads((tmp_path/'dataset_statistics.json').read_text())) == {'robodojo_eef'}


def test_10_epoch_step_count_matches_accelerate():
    from accelerate.data_loader import BatchSamplerShard
    from torch.utils.data import BatchSampler, SequentialSampler
    sampler = BatchSamplerShard(BatchSampler(SequentialSampler(range(1856102)), 24, drop_last=False), num_processes=8)
    assert 10*len(sampler) == 96680
