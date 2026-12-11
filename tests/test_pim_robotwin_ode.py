import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from examples.simBenchmarks.Robotwin.robotwin_eef import EEFNormProcessor, OdeExecutionHistory, eef20, pim_ode_start


def test_partial_chunk_reanchors_both_arms_and_episode_reset():
    identity = [0, 0, 0, 1, 0, 0, 0]
    measured = eef20(identity, identity, 0.8, 0.2, quaternion_order='wxyz')
    history = OdeExecutionHistory()
    np.testing.assert_array_equal(history.reference('one', 0, measured), measured)
    commands = np.zeros((32, 14), np.float32)
    angle = np.pi / 5
    commands[6] = [0.1, 0, 0, np.sin(angle / 2), 0, 0, 0.4,
                   0, 0.2, 0, 0, np.sin(angle / 2), 0, 0.7]
    history.remember('one', 0, commands)
    absolute = history.reference('one', 7, measured)
    np.testing.assert_allclose(absolute[[0, 11, 9, 19]], [0.1, 0.2, 0.4, 0.7])
    q = Rotation.from_euler('z', 0.3).as_quat(scalar_first=True)
    anchor = eef20([0.04, 0, 0, *q], [0, 0.1, 0, *q], 0, 1, quaternion_order='wxyz')
    stats = dict(norm_low=[-1] * 20, norm_high=[1] * 20, norm_clip=[2] * 20)
    start = pim_ode_start(absolute, anchor, stats)
    proc = EEFNormProcessor.__new__(EEFNormProcessor)
    proc.stats, proc.chunk_relative = {'action': stats}, True
    np.testing.assert_allclose(proc.unapply_actions(start[None], anchor=anchor)[0], absolute, atol=1e-6)
    np.testing.assert_array_equal(history.reference('two', 0, measured), measured)
    with pytest.raises(ValueError):
        history.reference('one', 33, measured)


def test_zero_displacement_starts_with_identity_rotation_and_absolute_grippers():
    identity = [0, 0, 0, 1, 0, 0, 0]
    measured = eef20(identity, identity, 0.2, 0.7, quaternion_order='wxyz')
    stats = dict(norm_low=[-1] * 20, norm_high=[1] * 20, norm_clip=[2] * 20)
    start = pim_ode_start(measured, measured, stats)
    np.testing.assert_allclose(start, measured, atol=1e-7)
