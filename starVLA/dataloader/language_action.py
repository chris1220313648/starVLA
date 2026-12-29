"""Generate motion text from a PIM action chunk in each arm's base frame."""
import numpy as np
from scipy.spatial.transform import Rotation


LANGUAGE_ACTION_FRAME = 'armbase_eef_language_action_v1'
LANGUAGE_ACTION_PROMPT = (
    "Describe each arm's upcoming motion in its base frame and the final gripper state."
)


# Keep the language order (x, z, y) separate from the numeric XYZ order.
MOTION_AXES = (
    (0, 'move forward', 'move back', 'cm'),
    (2, 'move up', 'move down', 'cm'),
    (1, 'move left', 'move right', 'cm'),
    (3, 'tilt left', 'tilt right', 'degrees'),
    (4, 'tilt back', 'tilt forward', 'degrees'),
    (5, 'rotate counterclockwise', 'rotate clockwise', 'degrees'),
)


def describe_language_action(state, actions, action_mask, *, targets=None) -> str | None:
    """Summarize the last complete target of each arm from raw, absolute EEF20.

    Positions are in metres. Gripper positions follow the RoboTwin convention
    (open at or above 0.5). Call before relative conversion and normalization.
    """
    state = np.asarray(state)
    actions = np.asarray(actions)
    mask = np.asarray(action_mask, dtype=bool)
    if state.shape != (20,) or actions.ndim != 2 or actions.shape[1] != 20 or mask.shape != actions.shape:
        raise ValueError('Expected EEF20 state (20,), actions (H, 20) and action_mask (H, 20)')

    arms, endpoints = [], []
    for name, offset in (('Left', 0), ('Right', 10)):
        arm = slice(offset, offset + 10)
        valid = np.flatnonzero(mask[:, arm].all(axis=1))
        if valid.size:
            arms.append(name)
            endpoints.append((state[arm], actions[valid[-1], arm]))
    if not arms:
        return None

    poses = np.asarray(endpoints, dtype=np.float64)
    if not np.isfinite(poses).all():
        raise ValueError('Non-finite language action endpoints')
    # The EEF20 rotation stores the first two columns of the rotation matrix.
    first, second = poses[..., 3:6], poses[..., 6:9]
    matrices = np.stack((first, second, np.cross(first, second)), axis=-1)
    relative = matrices[:, 1] @ matrices[:, 0].swapaxes(-1, -2)
    angles = Rotation.from_matrix(relative).as_euler('xyz', degrees=True)
    degrees = 10 * np.rint(angles / 10).astype(int)
    displacement = 100 * (poses[:, 1, :3] - poses[:, 0, :3])
    cm = np.rint(displacement).astype(int)

    descriptions = []
    for i, name in enumerate(arms):
        opened = bool(poses[i, 1, 9] >= 0.5)
        if targets is not None:
            targets[name.lower()] = dict(position_cm=displacement[i].tolist(), rotation_deg=angles[i].tolist(),
                                         gripper_open=opened)
        values = (*cm[i], *degrees[i])
        phrases = []
        for axis, positive, negative, unit in MOTION_AXES:
            value = values[axis]
            if value:
                phrases.append(f'{positive if value > 0 else negative} {abs(value)} {unit}')
        phrases.append('open gripper' if opened else 'close gripper')
        descriptions.append(f'{name} arm: ' + ', '.join(phrases))
    return '. '.join(descriptions)
