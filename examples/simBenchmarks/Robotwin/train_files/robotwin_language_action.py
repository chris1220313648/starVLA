"""Online LAP-style bimanual motion descriptions from absolute RoboTwin EEF20 poses."""
import numpy as np
from scipy.spatial.transform import Rotation


PROMPT = (
    "Describe the upcoming motion of the left and right arms in the fixed world frame. "
    "Use forward/left/up for positive X/Y/Z, tilt left/tilt back/rotate counterclockwise "
    "for positive rotations about X/Y/Z, and report the final gripper state. "
)


def describe_language_action(state, actions):
    """Summarize valid raw targets only. Rot6d stores the first two matrix columns."""
    poses = np.stack((state, actions[-1])).astype(np.float64).reshape(2, 2, 10)
    columns = poses[..., 3:9].reshape(2, 2, 2, 3)
    first, second = columns[:, :, 0], columns[:, :, 1]
    matrices = np.stack((first, second, np.cross(first, second)), axis=-1)
    # The product of the successive world-frame rotations telescopes to R_end @ R_start.T.
    relative = matrices[1] @ matrices[0].swapaxes(-1, -2)
    angles = Rotation.from_matrix(relative).as_euler('xyz', degrees=True)
    degrees = 10 * np.rint(angles / 10).astype(int)
    cm = np.rint(100 * (poses[-1, :, :3] - poses[0, :, :3])).astype(int)
    arms = []
    for i, arm in enumerate(('Left', 'Right')):
        x, y, z = cm[i]
        roll, pitch, yaw = degrees[i]
        phrases = []
        for value, positive, negative, unit in (
            (x, 'move forward', 'move back', 'cm'),
            (z, 'move up', 'move down', 'cm'),
            (y, 'move left', 'move right', 'cm'),
            (roll, 'tilt left', 'tilt right', 'degrees'),
            (pitch, 'tilt back', 'tilt forward', 'degrees'),
            (yaw, 'rotate counterclockwise', 'rotate clockwise', 'degrees'),
        ):
            if value:
                phrases.append(f'{positive if value > 0 else negative} {abs(value)} {unit}')
        phrases.append('open gripper' if poses[-1, i, 9] >= 0.5 else 'close gripper')
        arms.append(f'{arm} arm: ' + ', '.join(phrases))
    return '. '.join(arms)
