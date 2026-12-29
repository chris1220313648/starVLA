"""PIM supervision for RoboTwin Clean. The continuous action stream stays in world axes."""
import json
import math

import numpy as np

from starVLA.dataloader.language_action import describe_language_action
from starVLA.dataloader.pim_cot import format_head_boxes


# ALOHA-AgileX config.yml robot_pose composed with fl_base_joint / fr_base_joint
# in arx5_description_isaac.urdf. Columns of each matrix are base axes in world.
_ORIGINS = np.array([[-.297, -.4195, .782], [.3063, -.4185, .781]])
_BASE_ROTATIONS = np.array([[[math.cos(yaw), -math.sin(yaw), 0],
                             [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]]
                            for yaw in (math.pi / 2 + .02, math.pi / 2 + .01)])


def in_arm_bases(poses):
    """Convert world EEF20 positions and both rotation columns on a private copy."""
    result = np.array(poses, dtype=np.float64, copy=True, order='C')
    arms = result.reshape(-1, 2, 10)
    arms[..., :3] -= _ORIGINS
    vectors = arms[..., :9].reshape(-1, 2, 3, 3)
    vectors[...] = vectors @ _BASE_ROTATIONS
    return result


def motion_answer(state, actions, valid):
    """RoboTwin actions are already the next absolute poses, including the last target."""
    mask = np.broadcast_to(valid[:, None], actions.shape)
    text = describe_language_action(in_arm_bases(state), in_arm_bases(actions), mask)
    if not text:
        raise ValueError('Missing valid EEF motion endpoint')
    return f'<motion>{text}</motion>'


def quantize_box(coords):
    # Native GroundingPI uses two stages: pixel -> 0..1000 half-up -> 0..999.
    if len(coords) != 4:
        raise ValueError('Expected head xyxy pixels')
    tokens = []
    for pixel, extent in zip(coords, (640, 480, 640, 480)):
        if not 0 <= pixel <= extent:
            raise ValueError('Out-of-frame head box')
        scaled = math.floor(pixel * 1000 / extent + .5)
        tokens.append((scaled * 999 + 500) // 1000)
    return tokens


def visible_boxes(answer, metadata, catalog):
    """Filter by frame alignment and per-object visibility before grouping by label."""
    if (metadata['source_alignment_status'] != 'validated'
            or metadata['source_alignment_supervision_mask'] is not True):
        return '', 0
    objects = answer['bbox']['objects'].get('observation.images.cam_high', {})
    boxes = []
    for entity, pixels in objects.items():
        qc = metadata['bbox_geometry_candidates'].get(entity, {})
        if not (qc.get('geometry_qc_pass') and qc.get('original_visibility_supervision_mask')):
            continue
        coords = quantize_box(pixels)
        if coords[0] < coords[2] and coords[1] < coords[3]:
            boxes.append((catalog[entity], coords))
    return format_head_boxes(boxes)


def collect_boxes(rows, qc, catalog, stats):
    """Append one box string per transition. An empty string means motion only."""
    for episode, frame, index, answer, payload in zip(
            rows.episode_index, rows.frame_index, rows['index'], rows['annotation.cot'], qc.metadata_json,
            strict=True):
        meta = json.loads(payload)
        if (meta['native_episode_index'], meta['native_frame_index'], meta['native_index']) != (episode, frame, index):
            raise ValueError('RoboTwin general metadata identity mismatch')
        text, count = visible_boxes(json.loads(answer), meta, catalog)
        stats['box_frames'] += bool(count)
        stats['boxes'] += count
        stats['needs_review'] += meta['source_alignment_status'] == 'needs_review'
        yield text
