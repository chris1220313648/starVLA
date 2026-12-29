"""GroundingPI pose labels. All poses use metres and scalar-first (WXYZ) quaternions."""
from decimal import Decimal, ROUND_HALF_UP
import re

import numpy as np
from scipy.spatial.transform import Rotation


POSE_FIELDS = ('Camera', 'Left_in_Camera', 'Right_in_Camera', 'Left_in_Base', 'Right_in_Base')
_SEVEN = re.compile(r'(?:<(?:0|[1-9][0-9]{0,2})>){7}')


def check_pose_tokenizer(tokenizer):
    """Check the existing vocabulary once, including token boundaries in an answer."""
    tokens = [f'<{i}>' for i in range(1000)]
    ids = tokenizer.convert_tokens_to_ids(tokens)
    if (None in ids or len(set(ids)) != 1000 or tokenizer.unk_token_id in ids
            or tokenizer.encode(''.join(tokens), add_special_tokens=False) != ids):
        raise ValueError('Pose supervision requires the 1000 native GroundingPI coordinate tokens')


def _tokens(values, limit):
    # Match the original PIM point quantizer, including ties (zero maps to 500).
    bins = [((Decimal(str(v)) + limit) * 999 / (2 * limit)).to_integral_value(rounding=ROUND_HALF_UP)
            for v in values]
    return ''.join(f'<{v}>' for v in bins)


def xyz_tokens(point):
    if len(point) != 3 or not all(-2 <= v <= 2 for v in point):
        raise ValueError(f'Invalid 3D EEF point: {point}')
    return _tokens(point, 2)


def _canonical(q):
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError('Expected a finite nonzero quaternion')
    # At 180 degrees w is zero, so use the first nonzero vector component.
    return q / (norm if q[np.flatnonzero(q)[0]] > 0 else -norm)


def encode_pose_tokens(pose):
    """XYZ in [-2, 2] and WXYZ in [-1, 1] -> seven existing <0> ... <999> tokens."""
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError('Expected seven finite XYZ WXYZ values')
    return xyz_tokens(pose[:3]) + _tokens(_canonical(pose[3:]), 1)


def decode_pose_tokens(text):
    """Decode a bare seven-token string to a float64 XYZ WXYZ vector with unit rotation."""
    if not _SEVEN.fullmatch(text):
        raise ValueError('Expected exactly seven GroundingPI coordinate tokens')
    values = np.array(re.findall(r'<([0-9]+)>', text), dtype=np.float64) * (2 / 999) - 1
    values[:3] *= 2
    values[3:] = _canonical(values[3:])
    return values


def pose_targets(camera_in_base, state, arms, *, camera_only=False):
    """Build unquantized targets before EEF20 normalization. Omit unavailable labels."""
    poses = {}
    if camera_in_base is not None:
        camera = np.asarray(camera_in_base, dtype=np.float64)
        if camera.shape != (7,):
            raise ValueError('Expected camera XYZ WXYZ')
        # AgiBot carries null placeholders. Some sources also contain out-of-range sentinels.
        if (np.isfinite(camera).all() and np.max(np.abs(camera[:3])) <= 2
                and np.linalg.norm(camera[3:]) >= 1e-8):
            poses['Camera'] = np.r_[camera[:3], _canonical(camera[3:])]
    if camera_only:
        return poses

    state = np.asarray(state, dtype=np.float64)
    if state.shape != (20,):
        raise ValueError('Expected raw EEF20 state')
    if 'Camera' in poses:
        base_to_cam = Rotation.from_quat(poses['Camera'][[4, 5, 6, 3]]).inv()

    def add(name, xyz, rot):
        if np.max(np.abs(xyz)) <= 2:
            poses[name] = np.r_[xyz, rot.as_quat(canonical=True)[[3, 0, 1, 2]]]

    for arm, offset in (('left', 0), ('right', 10)):
        if arm not in arms:
            continue
        xyz, a, b = state[offset:offset + 9].reshape(3, 3)
        # EEF20 contains the first two columns of the EEF-to-base rotation matrix.
        matrix = np.column_stack((a, b, np.cross(a, b)))
        if not np.isfinite(matrix).all() or not np.isfinite(xyz).all() or np.linalg.det(matrix) < 1e-8:
            raise ValueError(f'Invalid {arm} EEF pose')
        rotation = Rotation.from_matrix(matrix)
        if 'Camera' in poses:
            add(arm.title() + '_in_Camera', base_to_cam.apply(xyz - camera[:3]), base_to_cam * rotation)
        add(arm.title() + '_in_Base', xyz, rotation)
    return poses


def format_pose_labels(poses):
    """One field per line, preserving a stable order for partial and single-arm labels."""
    return '\n'.join(f'{name}:{encode_pose_tokens(poses[name])}' for name in POSE_FIELDS if name in poses)
