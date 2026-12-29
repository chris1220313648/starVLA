"""Optional LeRobot v3 CoT sidecars and online EEF motion text for PIM."""
from functools import lru_cache
from html import escape
import json
from pathlib import Path

from .language_action import LANGUAGE_ACTION_FRAME, LANGUAGE_ACTION_PROMPT, describe_language_action
from .pim_pose import format_pose_labels, pose_targets, xyz_tokens

ROBOTWIN_BBOX_MOTION_FRAME = 'head_xyxy_999_armbase_motion_v1'
ROBOTWIN_BOX_PROMPT = 'Locate visible objects in the head view using bounding boxes on a 0-999 grid.\n'


_ALL = 'Predict the current subtask, target boxes, 3D points or trajectories, and arm motion.'
_CAMERA = 'Predict the head camera pose in the arm base frame.'
_POSE = _CAMERA + ' Give each present end effector pose in the head camera and arm base frames.'
_FORMAT = ' Use XYZ in metres and WXYZ, mapped from -2 to 2 and -1 to 1 respectively onto 0-999.'
COMBINED_PROFILES = ('all', 'all_camera_pose', 'all_pose')
POSE_PROFILES = ('camera_pose', 'pose', 'all_camera_pose', 'all_pose')
PIM_COT_PROMPTS = {
    'general': 'Describe the current subtask.',
    'bbox': 'Locate the current manipulation targets in the head view on a 0-999 grid.',
    'bbox_point': (
        'Locate the manipulation target in the head view on a 0-999 grid. '
        'Give the arm and its 3D interaction point or future trajectory in the annotated EEF frame '
        'using 0-999 for -2 to 2 metres per axis.'
    ),
    'language_action': LANGUAGE_ACTION_PROMPT,
    'all': _ALL,
    'camera_pose': _CAMERA + _FORMAT,
    'pose': _POSE + _FORMAT,
    'all_camera_pose': _ALL + ' ' + _CAMERA + _FORMAT,
    'all_pose': _ALL + ' ' + _POSE + _FORMAT,
}
PIM_COT_FRAMES = {
    'general': 'subtask_text_v1',
    'bbox': 'head_xyxy_999_v1',
    'bbox_point': 'head_xyxy_999_tcp_xyz_2m_v1',
    'language_action': LANGUAGE_ACTION_FRAME,
    'all': 'pim_multiview_combined_v1',
    'camera_pose': 'head_to_armbase_xyz_wxyz_999_v1',
    'pose': 'head_eef_armbase_xyz_wxyz_999_v1',
    'all_camera_pose': 'pim_combined_camera_pose_v1',
    'all_pose': 'pim_combined_head_eef_pose_v1',
}


@lru_cache(maxsize=32)
def _read_json(path):
    """Bound the number of decoded episodes per worker, including missing labels."""
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return None


def _box_key(label, coords):
    if len(coords) != 4 or not all(type(v) is int and 0 <= v <= 999 for v in coords):
        raise ValueError(f'Invalid 0-999 box: {coords}')
    x1, y1, x2, y2 = coords
    if x1 > x2 or y1 > y2 or not label.strip():
        raise ValueError(f'Invalid target: {label!r} {coords}')
    tokens = ''.join(f'<{v}>' for v in coords)
    return escape(label.strip(), quote=False), tokens


def format_head_boxes(boxes):
    """Return PIM text and the number of distinct (name, xyxy) annotations."""
    objects = {_box_key(label, coords): [] for label, coords in boxes}
    return _object_text(objects), len(objects)


def _object_text(objects):
    # Native GroundingPI groups boxes by name. Keep each 3D annotation
    # next to its own box, even when two objects have the same name.
    groups = {}
    for (label, tokens), geometry in objects.items():
        key = (label, tokens if geometry else None)
        groups.setdefault(key, []).append(tokens)
    entries = []
    for (label, paired_box), boxes in groups.items():
        geometry = objects[label, paired_box] if paired_box else ()
        entries.append(f'<|object_ref_start|>{label}<|object_ref_end|>'
                       f'<|box_start|>{",".join(boxes)}<|box_end|>' + ''.join(dict.fromkeys(geometry)))
    return ','.join(entries)


def _pair_text(pair, frame, stop):
    arm, frames, points = pair['arm'], pair['frames'], pair['xyz_m']
    if (arm not in ('left', 'right') or not frames or frames[0] != frame or
            len(frames) != len(points) or any(a >= b for a, b in zip(frames, frames[1:]))):
        raise ValueError('Invalid arm, timestamps or XYZ count in bbox_point')
    # A sidecar can extend past a gap removed by the cleaning index. Never
    # turn a truncated path into an apparent interaction endpoint.
    if frames[-1] >= stop:
        return None
    if pair['mode'] == 'exact' and len(frames) == 1:
        return f'{arm[0].upper()}:<point_3d>{xyz_tokens(points[0])}</point_3d>'
    if pair['mode'] == 'future' and len(frames) > 1:
        # The first recorded point is the observation itself.
        tokens = ''.join(xyz_tokens(p) for p in points[1:])
        return f'<robot_{arm}>{tokens}</robot>'
    raise ValueError('Expected a single exact point or a future trajectory')


def _offline_text(records, frame, stop, arms, targets=None):
    lines = []
    if 'general' in records:
        for segment in records['general']['segments']:
            caption = segment['caption'].strip()
            if caption and segment['lo'] <= frame < segment['hi']:
                lines.append(f'<subtask>{escape(caption, quote=False)}</subtask>')
    # The v3 bbox_point file repeats the paired boxes. Attach their geometry
    # to the corresponding box, emitting that box just once in "all" mode.
    objects = {}
    raw = {}

    def add_box(record, target, box):
        key = _box_key(target['label'], box[4])
        objects.setdefault(key, [])
        if targets is not None:
            wh = record['video']['wh']
            if len(wh) != 2 or min(wh) <= 0 or targets.setdefault('wh', wh) != wh:
                raise ValueError('Invalid or inconsistent CoT video dimensions')
            raw.setdefault(key, dict(label=target['label'].strip(), xyxy_px=box[3], geometry=[]))
        return key

    if 'bbox' in records:
        for target in records['bbox']['targets']:
            for box in target['boxes']:
                if box[0] == frame:
                    add_box(records['bbox'], target, box)
    if 'bbox_point' in records:
        record = records['bbox_point']
        for pair in record['pairs']:
            if pair['box'][0] != frame or pair['arm'] not in arms:
                continue
            if pair['target_index'] < 0 or pair['box_index'] < 0:
                raise ValueError('Negative target or box index in bbox_point')
            target = record['targets'][pair['target_index']]
            if (target['boxes'][pair['box_index']] != pair['box'] or
                    any(target[key] != pair[key] for key in ('arm', 'uid', 'entity'))):
                raise ValueError('bbox_point does not match its target')
            text = _pair_text(pair, frame, stop)
            if text:
                key = add_box(record, target, pair['box'])
                if targets is not None and text not in objects[key]:
                    future = pair['mode'] == 'future'
                    start = 1 if future else 0
                    raw[key]['geometry'].append(dict(kind='traj' if future else 'point3d', arm=pair['arm'],
                                                     frames=pair['frames'][start:], xyz_m=pair['xyz_m'][start:]))
                objects[key].append(text)
    if objects:
        lines.append(_object_text(objects))
        if targets is not None:
            targets['boxes'] = list(raw.values())
    return lines


class PimCoT:
    """Read matching sidecars from a mirrored source tree without changing the lowdim cache."""

    def __init__(self, profile, root=None, *, allow_legacy_false_mask=False):
        if profile not in PIM_COT_PROMPTS:
            raise ValueError(f'Unknown PIM CoT profile: {profile}')
        if not isinstance(allow_legacy_false_mask, bool):
            raise ValueError('cot_allow_legacy_false_mask must be a boolean')
        self.profile = profile
        self.allow_legacy_false_mask = allow_legacy_false_mask
        self.root = None
        if profile not in ('language_action', 'pose', 'camera_pose') and root is not None and (root / 'cot').is_dir():
            self.root = root / 'cot'
            info = _read_json(root / 'meta' / 'info.json') or {}
            self.chunk_size = int(info.get('chunks_size', 1000))
            if self.chunk_size <= 0:
                raise ValueError(f'Invalid chunks_size in {root}')

    def _records(self, meta, episode, frame, stop, *, kinds=None):
        if self.root is None:
            return {}
        index = int(episode['episode_index'])
        stem = Path(f'chunk-{index // self.chunk_size:03d}') / f'episode_{index:06d}.json'
        if kinds is None:
            kinds = ('general', 'bbox', 'bbox_point') if self.profile in COMBINED_PROFILES else (self.profile,)
        records = {}
        for kind in kinds:
            path = self.root / kind / stem
            record = _read_json(path)
            if record is None:
                continue
            mask = record.get('training_mask')
            if mask is not True and not (self.allow_legacy_false_mask and mask is False):
                continue
            if (record['episode_index'] != index or record['fps'] != meta['fps'] or
                    not 0 <= frame < stop <= record['length'] or
                    ('frame_offset' not in episode and record['length'] != stop)):
                raise ValueError(f'CoT episode or timeline mismatch: {path}')
            if kind != 'general':
                head = meta['cameras']['head']
                if head is None:
                    continue
                camera = meta.get('video_keys', {}).get(head, head)
                video = record['video']
                if video['feature'] != f'observation.images.{camera}':
                    raise ValueError(f'CoT camera mismatch: {path}')
                start = round(episode[f'videos/observation.images.{head}/from_timestamp'] * meta['fps'])
                if video['start'] != start:
                    raise ValueError(f'CoT video offset mismatch: {path}')
            records[kind] = record
        return records

    def geometry_frames(self, meta, episode):
        """Find sparse labels on the retained segment without loading images or actions."""
        start = int(episode.get('frame_offset', 0))
        stop = start + int(episode['length'])
        records = self._records(meta, episode, start, stop, kinds=('bbox_point',))
        for pair in records.get('bbox_point', {}).get('pairs', ()):
            frame = pair['box'][0]
            if start <= frame < stop and pair['arm'] in meta['arms'] and _pair_text(pair, frame, stop):
                yield frame, pair['mode']

    def labels(self, meta, episode, frame, state, actions, mask, *, camera_in_base=None, include_targets=False):
        """Use the original episode's frame number and raw, absolute action targets."""
        stop = int(episode.get('frame_offset', 0)) + int(episode['length'])
        records = self._records(meta, episode, frame, stop)
        targets = {} if include_targets else None
        lines = _offline_text(records, frame, stop, meta['arms'], targets)
        if self.profile == 'language_action' or self.profile in COMBINED_PROFILES:
            motion = describe_language_action(state, actions, mask,
                                              targets=targets.setdefault('motion', {}) if include_targets else None)
            if motion:
                lines.append(f'<motion>{motion}</motion>')
        if self.profile in POSE_PROFILES:
            poses = pose_targets(camera_in_base, state, meta['arms'],
                                 camera_only=self.profile in ('camera_pose', 'all_camera_pose'))
            if poses:
                lines.append(format_pose_labels(poses))
                if include_targets:
                    targets['poses'] = {k: v.tolist() for k, v in poses.items()}
        result = dict(cot='\n'.join(lines) or None, cot_coordinate_frame=PIM_COT_FRAMES[self.profile])
        if include_targets:
            result['cot_targets'] = targets
        return result
