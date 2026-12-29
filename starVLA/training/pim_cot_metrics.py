"""Decode autonomous PIM CoT answers and compare with unquantized validation targets."""
from collections import Counter, defaultdict
from html import unescape
import re

import numpy as np
from scipy.optimize import linear_sum_assignment

from starVLA.dataloader.language_action import MOTION_AXES
from starVLA.dataloader.pim_pose import POSE_FIELDS, decode_pose_tokens


_OBJECT = re.compile(r'<\|object_ref_start\|>([^<>]+)<\|object_ref_end\|>\s*'
                     r'<\|box_start\|>([^|]*)<\|box_end\|>')
_GEOMETRY = re.compile(r'\s*(?:([LR]):\s*<point_3d>(.*?)</point_3d>|<robot_(left|right)>(.*?)</robot>)', re.S)
_DIRECTIONS = {(phrase, unit): (axis, sign) for axis, pos, neg, unit in MOTION_AXES
               for phrase, sign in ((pos, 1), (neg, -1))}
KINDS = ('general', 'bbox', 'point3d', 'traj', 'motion')
POSE_KINDS = tuple(name.lower() for name in POSE_FIELDS)


def _coordinates(text):
    if not re.fullmatch(r'(?:<[0-9]{1,3}>)+', text.strip()):
        return []
    return [int(value) for value in re.findall(r'<([0-9]+)>', text)]


def _decode_arm(text):
    phrases = [s.strip() for s in text.split(',')]
    if phrases[-1] not in ('open gripper', 'close gripper'):
        return None
    axes = {}
    for phrase in phrases[:-1]:
        match = re.fullmatch(r'([a-z ]+) ([0-9]{1,6}) (cm|degrees)', phrase)
        if not match:
            return None
        name, magnitude, unit = match.groups()
        direction = _DIRECTIONS.get((name, unit))
        if not direction or direction[0] in axes:
            return None
        axis, sign = direction
        axes[axis] = sign * int(magnitude)
    values = [axes.get(axis, 0) for axis in range(6)]
    return dict(position_cm=values[:3], rotation_deg=values[3:], gripper_open=phrases[-1] == 'open gripper')


def decode_cot(text, wh=None):
    """Keep complete fields when another field is malformed or the answer ends early."""
    text = text or ''
    boxes, motion, invalid = [], {}, Counter()
    captions = [unescape(s.strip()) for s in re.findall(r'<subtask>([^<>]+)</subtask>', text) if s.strip()]
    invalid['general'] = text.count('<subtask>') - len(captions)
    # Count opening tags first so truncated and orphaned geometry remains visible.
    invalid['bbox'] = max(text.count('<|object_ref_start|>'), text.count('<|box_start|>'))
    invalid['point3d'] = text.count('<point_3d>')
    invalid['traj'] = text.count('<robot_left>') + text.count('<robot_right>')
    for obj in _OBJECT.finditer(text):
        label, group = obj.groups()
        invalid['bbox'] -= 1
        entries = group.split(',')
        for entry in entries:
            q = _coordinates(entry)
            if len(q) != 4 or q[0] > q[2] or q[1] > q[3] or not label.strip():
                invalid['bbox'] += 1
                continue
            box = dict(label=unescape(label.strip()), xyxy_q=q, geometry=[])
            if wh is not None:
                box['xyxy_px'] = [v * wh[i % 2] / 999 for i, v in enumerate(q)]
            boxes.append(box)
            if len(entries) != 1:
                continue  # Grouped boxes have no unambiguous geometry binding.
            cursor = obj.end()
            while match := _GEOMETRY.match(text, cursor):
                cursor = match.end()
                side, point, arm, path = match.groups()
                kind = 'point3d' if side else 'traj'
                values = _coordinates(point if side else path)
                if not values or len(values) % 3 or (side and len(values) != 3):
                    continue
                if side:
                    arm = {'L': 'left', 'R': 'right'}[side]
                xyz = (np.asarray(values).reshape(-1, 3) * (4.0 / 999) - 2).tolist()
                box['geometry'].append(dict(kind=kind, arm=arm, xyz_m=xyz))
                invalid[kind] -= 1
    invalid['motion'] = text.count('<motion>')
    for body in re.findall(r'<motion>([^<>]*)</motion>', text):
        invalid['motion'] -= 1
        for part in body.strip().removesuffix('.').split('. '):
            arm, _, phrases = part.partition(' arm: ')
            decoded = _decode_arm(phrases)
            if arm not in ('Left', 'Right') or arm.lower() in motion or decoded is None:
                invalid['motion'] += 1
                continue
            motion[arm.lower()] = decoded
    poses = {}
    for line in text.splitlines():
        field, _, body = line.partition(':')
        if field not in POSE_FIELDS:
            continue
        if field in poses:
            invalid[field.lower()] += 1
            continue
        try:
            poses[field] = decode_pose_tokens(body.strip()).tolist()
        except ValueError:
            invalid[field.lower()] += 1
    return dict(general=captions, boxes=boxes, motion=motion, poses=poses, invalid=dict(+invalid))


def _match_boxes(targets, predictions):
    if not targets or not predictions:
        return
    truth = np.asarray([box['xyxy_px'] for box in targets], dtype=float)[:, None, :]
    pred = np.asarray([box['xyxy_px'] for box in predictions], dtype=float)[None, :, :]
    lo = np.maximum(truth[..., :2], pred[..., :2])
    hi = np.minimum(truth[..., 2:], pred[..., 2:])
    intersection = np.maximum(0, hi - lo).prod(-1)
    union = ((truth[..., 2:] - truth[..., :2]).prod(-1) +
             (pred[..., 2:] - pred[..., :2]).prod(-1) - intersection)
    iou = np.divide(intersection, union, out=np.zeros_like(union), where=union > 0)
    rows, cols = linear_sum_assignment(iou, maximize=True)
    for i, j in zip(rows, cols):
        yield targets[i], predictions[j], float(iou[i, j])


def _counts(data):
    boxes = data.get('boxes', [])
    counts = Counter(general=len(data.get('general', [])), bbox=len(boxes), motion=len(data.get('motion', {})))
    counts.update(g['kind'] for box in boxes for g in box['geometry'])
    counts.update(field.lower() for field in data.get('poses', {}))
    return counts


def _by_arm(box):
    groups = defaultdict(list)
    for item in box['geometry']:
        groups[item['kind'], item['arm']].append(item['xyz_m'])
    return groups


def score_cot(example, prediction):
    """Return additive statistics and a serializable comparison, without substituting rounded labels for GT."""
    raw = example['cot_targets']
    actual = decode_cot(prediction['text'], raw.get('wh'))
    expected = decode_cot(example.get('cot'), raw.get('wh'))
    truth = _counts(raw)
    truth['general'] = len(expected['general'])
    parsed = _counts(actual)
    matches = Counter(general=min(parsed['general'], truth['general']))
    stats = Counter(cot_generated=1, cot_truncated=int(prediction['truncated']))

    def measure(name, value):
        stats[name + '_sum'] += float(value)
        stats[name + '_count'] += 1

    for gt, pred, iou in _match_boxes(raw.get('boxes', []), actual['boxes']):
        matches['bbox'] += 1
        measure('bbox_iou', iou)
        measure('bbox_name_accuracy', gt['label'] == pred['label'])
        measure('bbox_mae_px', np.abs(np.subtract(gt['xyxy_px'], pred['xyxy_px'])).mean())
        predicted = _by_arm(pred)
        for (kind, arm), paths in _by_arm(gt).items():
            for target, path in zip(paths, predicted[kind, arm]):
                matches[kind] += 1
                if kind == 'traj':
                    measure('traj_length_match_rate', len(target) == len(path))
                    if len(target) != len(path):
                        continue
                distances = 1000 * np.linalg.norm(np.subtract(path, target), axis=-1)
                if kind == 'point3d':
                    measure('point3d_l2_mm', distances[0])
                else:
                    measure('traj_ade_mm', distances.mean())
                    measure('traj_fde_mm', distances[-1])

    for arm, gt in raw.get('motion', {}).items():
        pred = actual['motion'].get(arm)
        if pred is None:
            continue
        matches['motion'] += 1
        measure('motion_position_mae_cm', np.abs(np.subtract(gt['position_cm'], pred['position_cm'])).mean())
        delta = np.subtract(gt['rotation_deg'], pred['rotation_deg'])
        measure('motion_rotation_mae_deg', np.abs((delta + 180) % 360 - 180).mean())
        measure('gripper_accuracy', gt['gripper_open'] == pred['gripper_open'])

    for field, gt in raw.get('poses', {}).items():
        pred = actual['poses'].get(field)
        if pred is None:
            continue
        kind = field.lower()
        matches[kind] += 1
        measure(kind + '_l2_mm', 1000 * np.linalg.norm(np.subtract(pred[:3], gt[:3])))
        dot = np.clip(abs(np.dot(pred[3:], gt[3:])), 0, 1)
        measure(kind + '_rotation_deg', 2 * np.degrees(np.arccos(dot)))

    kinds = [kind for kind in (*KINDS, *POSE_KINDS) if truth[kind]]
    for kind in kinds:
        # Sparse sidecars do not supply negative labels for unannotated families.
        stats[kind + '_samples'] = 1
        stats[kind + '_gt'] = truth[kind]
        stats[kind + '_matched'] = matches[kind]
        stats[kind + '_missing'] = truth[kind] - matches[kind]
        stats[kind + '_extra'] = parsed[kind] - matches[kind]
        stats[kind + '_invalid'] = actual['invalid'].get(kind, 0)
        stats[kind + '_parse_failures'] = int(not parsed[kind] or kind in actual['invalid'])
        stats[kind + '_truncated'] = int(prediction['truncated'])
    record = {key: example.get(key) for key in
              ('validation_index', 'source', 'dataset_name', 'episode_index', 'frame_index', 'lang')}
    record.update(types=kinds, gt_text=example.get('cot'), predicted_text=prediction['text'],
                  truncated=prediction['truncated'], raw_targets=raw, decoded_labels=expected,
                  decoded_prediction=actual, metrics=cot_metrics(stats))
    return stats, record


def cot_metrics(stats):
    """Divide only after pooling all rank-local numerators and denominators."""
    metrics = {k: v for k, v in stats.items() if not k.endswith('_sum')}
    for name, value in stats.items():
        if name.endswith('_sum'):
            key = name.removesuffix('_sum')
            metrics[key] = value / stats[key + '_count']
    if stats['cot_generated']:
        metrics['cot_truncation_rate'] = stats['cot_truncated'] / stats['cot_generated']
    for kind in (*KINDS, *POSE_KINDS):
        if kind in POSE_KINDS and not stats[kind + '_gt']:
            continue
        if stats['cot_generated']:
            metrics[kind + '_gt'] = stats[kind + '_gt']
            metrics[kind + '_samples'] = stats[kind + '_samples']
            metrics[kind + '_coverage'] = stats[kind + '_samples'] / stats['cot_generated']
        if stats[kind + '_gt']:
            metrics[kind + '_match_rate'] = stats[kind + '_matched'] / stats[kind + '_gt']
            metrics[kind + '_parse_rate'] = 1 - stats[kind + '_parse_failures'] / stats[kind + '_samples']
            metrics[kind + '_truncation_rate'] = stats[kind + '_truncated'] / stats[kind + '_samples']
    return metrics
