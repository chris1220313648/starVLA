import numpy as np
import pytest
from omegaconf import OmegaConf

from examples.simBenchmarks.LIBERO.train_files.libero_history_dataset import LiberoHistoryDataset
from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset
from starVLA.dataloader.gr00t_lerobot.registry import ROBOT_TYPE_CONFIG_MAP


@pytest.mark.parametrize('frame, expected', [
    (0, [0, 0, 0, 0, 0]),
    (39, [0, 39, 39, 39, 39]),
    (80, [0, 0, 40, 80, 80]),
    (200, [0, 80, 120, 160, 200]),
])
def test_history_uses_episode_first_frame_and_never_future_frames(monkeypatch, frame, expected):
    dataset = LiberoHistoryDataset.__new__(LiberoHistoryDataset)
    dataset.history_frames, dataset.history_stride, dataset.history_padding = 4, 40, 'current_at_end'
    dataset._delta_indices = {'video.primary_image': np.array([0])}
    monkeypatch.setattr(LeRobotSingleDataset, 'get_video',
                        lambda self, trajectory, key, base: self.delta_indices[key] + base)
    np.testing.assert_array_equal(dataset.get_video(2, 'video.primary_image', frame), expected)


@pytest.mark.parametrize('jitter, frame, valid_actions', [(0.0, 0, 32), (0.2, 39, 1)])
def test_history_packing_preserves_actions_state_and_camera_order(monkeypatch, jitter, frame, valid_actions):
    dataset = LiberoHistoryDataset.__new__(LiberoHistoryDataset)
    config = ROBOT_TYPE_CONFIG_MAP['groundingpi_pi05_history_franka']
    dataset._modality_keys = {key: value.modality_keys for key, value in config.modality_config().items()}
    dataset.data_cfg = OmegaConf.create(dict(state_action_dtype='float32', image_size=[224, 448], include_state=True))
    dataset.tag, dataset.color_jitter = 'franka', jitter
    data = {key: np.full((32, 1), i, dtype=np.float32) for i, key in enumerate(config.action_keys)}
    data.update({key: np.full((1, 1), i / 8, dtype=np.float32) for i, key in enumerate(config.state_keys)})
    data[config.language_keys[0]] = ['pick up the cup']
    # Duplicate current frames must remain identical after augmentation.
    data[config.video_keys[0]] = np.full((5, 8, 8, 3), [180, 60, 40], dtype=np.uint8)
    data[config.video_keys[1]] = np.full((5, 8, 8, 3), [40, 60, 180], dtype=np.uint8)
    dataset._trajectory_ids, dataset._trajectory_lengths = np.array([3]), np.array([40])
    dataset._delta_indices = {key: np.asarray(config.action_indices) for key in config.action_keys}
    monkeypatch.setattr(LeRobotSingleDataset, 'get_step_data', lambda *args: data)
    sample = dataset._pack_sample(dataset.get_step_data(3, frame))
    np.testing.assert_array_equal(sample['action_mask'], np.arange(32) < valid_actions)
    assert sample['action'].shape == (32, 7) and sample['action'].dtype == np.float32
    np.testing.assert_array_equal(sample['action'][0], np.arange(7))
    np.testing.assert_array_equal(sample['state'], np.arange(8)[None] / 8)
    assert sample['lang'] == 'pick up the cup' and 'cot' not in sample
    assert len(sample['image']) == 5 and all(image.size == (448, 224) for image in sample['image'])
    for image in sample['image']:
        left, right = image.getpixel((0, 0)), image.getpixel((224, 0))
        assert left[0] > left[2] and right[2] > right[0]
        np.testing.assert_array_equal(image, sample['image'][0])


def test_legacy_libero_action_horizon_is_unchanged():
    assert ROBOT_TYPE_CONFIG_MAP['groundingpi_pi05_franka'].action_indices == list(range(16))
    assert ROBOT_TYPE_CONFIG_MAP['groundingpi_pi05_history_franka'].action_indices == list(range(32))
