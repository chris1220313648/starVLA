"""Numerical PIM CoT comparisons use free text and original units."""
import numpy as np
import pytest

from starVLA.dataloader.pim_cot import PimCoT
from starVLA.training.pim_cot_metrics import cot_metrics, decode_cot, score_cot


def box(label, tokens):
    return (f'<|object_ref_start|>{label}<|object_ref_end|>'
            f'<|box_start|>{tokens}<|box_end|>')


def compare(raw, text, *, gt=None, truncated=False):
    stats, record = score_cot(dict(cot=gt, cot_targets=raw), dict(text=text, truncated=truncated))
    assert cot_metrics(stats) == record['metrics']
    return record['metrics']


def test_yam_32145_frame_204_quantization_is_not_zero_error():
    target = dict(label='purple towel', xyxy_px=[505., 126., 598., 206.], geometry=[
        dict(kind='point3d', arm='right', xyz_m=[[.3772421181201935, -.5343246459960938, .013734648935496807]])])
    caption = box('purple towel', '<788><350><933><571>') + 'R:<point_3d><594><366><503></point_3d>'
    metrics = compare(dict(wh=[640, 360], boxes=[target]), caption, gt=caption)
    assert metrics['point3d_l2_mm'] == pytest.approx(1.1887747558)
    assert metrics['bbox_mae_px'] == pytest.approx(.20445445445)
    assert metrics['bbox_name_accuracy'] == 1
    assert .99 < metrics['bbox_iou'] < 1


def test_multibox_matching_by_iou_then_arm_and_kind():
    a = dict(label='a', xyxy_px=[0, 0, 100, 100], geometry=[
        dict(kind='point3d', arm='left', xyz_m=[[-2., 2., -2.]])])
    b = dict(label='b', xyxy_px=[400, 500, 600, 700], geometry=[
        dict(kind='traj', arm='right', xyz_m=[[2., 2., 2.], [-2., -2., -1.999]])])
    raw = dict(wh=[999, 999], boxes=[a, b])
    first = box('a', '<400><500><600><700>') + '<robot_right><999><999><999><0><0><0></robot>'
    second = box('b', '<0><0><100><100>') + 'L:<point_3d><0><999><0></point_3d>'
    text = first + ',' + second
    result = compare(raw, text)
    assert result['bbox_name_accuracy'] == 0
    assert result['bbox_iou'] == 1 and result['bbox_mae_px'] == 0
    assert result['point3d_l2_mm'] == 0 and result['point3d_matched'] == 1
    assert result['traj_ade_mm'] == pytest.approx(.5)
    assert result['traj_fde_mm'] == pytest.approx(1.)
    result = compare(raw, text.replace('L:', 'R:').replace('<0><0><0></robot>', '</robot>'))
    assert result['traj_length_match_rate'] == 0
    assert result['point3d_missing'] == result['point3d_extra'] == 1
    assert all(key not in result for key in ('traj_ade_mm', 'traj_fde_mm', 'point3d_l2_mm'))
    result = compare(raw, box('b', '<400><500><600><700>,<0><0><100><100>,<0><0><5><5>'))
    assert result['bbox_iou'] == 1 and result['bbox_extra'] == 1
    assert result['traj_missing'] == 1 and result['point3d_missing'] == 1


def test_partial_malformed_truncated_and_unlabelled():
    raw = dict(wh=[100, 100], boxes=[dict(label='cup', xyxy_px=[1, 2, 3, 4], geometry=[
        dict(kind='point3d', arm='left', xyz_m=[[0., 0., 0.]])])])
    for invalid in ['<1000><20><30><40>', '<30><20><10><40>', '<1><2>', 'bad', '<-1><20><30><40>']:
        result = compare(raw, box('cup', invalid))
        assert result['bbox_invalid'] == result['bbox_missing'] == 1
        assert 'bbox_iou' not in result
    text = box('cup', '<10><20><30><40>') + 'L:<point_3d><500><5'
    result = compare(raw, text, truncated=True)
    assert result['bbox_matched'] == 1
    assert result['point3d_truncated'] == result['point3d_invalid'] == result['point3d_parse_failures'] == 1
    assert result['point3d_match_rate'] == 0 and 'point3d_l2_mm' not in result
    missing = compare(raw, '')
    assert missing['bbox_parse_rate'] == 0 and missing['bbox_missing'] == 1
    unlabelled = compare({}, text)
    assert unlabelled['bbox_gt'] == unlabelled['bbox_coverage'] == 0
    assert 'bbox_match_rate' not in unlabelled and 'bbox_extra' not in unlabelled


def test_raw_bimanual_motion_and_partial_decode():
    state = np.asarray([0., 0., 0., 1., 0., 0., 0., 1., 0., 0.] * 2)
    actions = np.tile(state, (3, 1))
    actions[0, :3] = [.044, -.026, .006]
    actions[0, 9] = .5
    actions[1, 10:13] = [-.01, .01, -.01]
    actions[2, 19] = .8
    mask = np.zeros_like(actions, dtype=bool)
    mask[0, :10] = mask[1, 10:] = True
    args = ({'arms': ['left', 'right']}, {'length': 3}, 0, state, actions, mask)
    reader = PimCoT('language_action')
    row = reader.labels(*args, include_targets=True)
    assert 'cot_targets' not in reader.labels(*args)
    raw = row['cot_targets']
    assert raw['motion']['left']['position_cm'] == pytest.approx([4.4, -2.6, .6])
    assert raw['motion']['right']['gripper_open'] is False
    result = compare(raw, row['cot'])
    assert result['motion_position_mae_cm'] == pytest.approx(.2)
    assert result['motion_rotation_mae_deg'] == 0 and result['gripper_accuracy'] == 1
    raw['motion']['right']['rotation_deg'] = [10, -20, 179]
    result = compare(raw, '<motion>Left arm: move up 3 cm, move down 1 cm, open gripper. '
                     'Right arm: tilt left 10 degrees, tilt forward 20 degrees, rotate clockwise 180 degrees, '
                     'open gripper</motion>')
    assert result['motion_rotation_mae_deg'] == pytest.approx(1 / 3)
    assert result['motion_position_mae_cm'] == 1 and result['gripper_accuracy'] == 0
    assert result['motion_matched'] == result['motion_missing'] == result['motion_invalid'] == 1
    assert decode_cot('<motion>Left arm: tilt right 10 cm, open gripper</motion>')['motion'] == {}
