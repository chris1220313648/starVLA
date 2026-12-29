import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from starVLA.dataloader.language_action import describe_language_action


def test_language_action_base_axes_and_grippers():
    # Match the RoboTwin motion vocabulary at a nonidentity initial orientation.
    poses = np.zeros((2, 2, 10))
    poses[1, 0, :3] = [-0.02, 0.014, 0.03]
    poses[1, 1, :3] = [0.02, -0.014, -0.03]
    poses[:, :, 9] = [[1, 0], [0.49, 0.51]]
    start = Rotation.from_euler('z', 179, degrees=True)
    ends = [Rotation.from_euler('xyz', [22, -12, 32], degrees=True) * start,
            Rotation.from_euler('z', -169, degrees=True)]
    for i, end in enumerate(ends):
        for frame, rotation in enumerate((start, end)):
            poses[frame, i, 3:9] = rotation.as_matrix()[:, :2].T.flatten()
    state, action = poses.reshape(2, 20)
    intermediate = state.copy()
    intermediate[3:9] = (Rotation.from_euler('y', 70, degrees=True) * start).as_matrix()[:, :2].T.flatten()
    actions = np.stack((intermediate, action))
    assert describe_language_action(state, actions, np.ones_like(actions, dtype=bool)) == (
        'Left arm: move back 2 cm, move up 3 cm, move left 1 cm, tilt left 20 degrees, '
        'tilt forward 10 degrees, rotate counterclockwise 30 degrees, close gripper. '
        'Right arm: move forward 2 cm, move down 3 cm, move right 1 cm, '
        'rotate counterclockwise 10 degrees, open gripper')


def test_language_action_uses_last_complete_target_per_arm():
    state = np.array([0., 0., 0., 1., 0., 0., 0., 1., 0., 0.] * 2)
    actions = np.tile(state, (4, 1))
    actions[0, 0] = 0.01
    actions[1, :10] = np.nan
    actions[2, 12] = -0.04
    actions[2, 19] = 0.5
    actions[3] = np.nan
    mask = np.ones_like(actions, dtype=bool)
    mask[1:, :10] = False
    mask[3] = False
    assert describe_language_action(state, actions, mask) == (
        'Left arm: move forward 1 cm, close gripper. Right arm: move down 4 cm, open gripper')
    mask[:, :10] = False
    state[:10] = np.nan
    assert describe_language_action(state, actions, mask) == 'Right arm: move down 4 cm, open gripper'
    mask[:, 19] = False  # No complete arm targets remain.
    assert describe_language_action(state, actions, mask) is None


def test_language_action_short_window_and_mask_shape():
    state = np.array([0., 0., 0., 1., 0., 0., 0., 1., 0., 1.] * 2)
    actions = state[None].copy()
    actions[0, 0] = 0.004
    mask = np.ones_like(actions, dtype=bool)
    mask[:, 10:] = False
    assert describe_language_action(state, actions, mask) == 'Left arm: open gripper'
    assert describe_language_action(state, actions[:0], mask[:0]) is None
    with pytest.raises(ValueError, match='action_mask'):
        describe_language_action(state, actions, mask[:, 0])
