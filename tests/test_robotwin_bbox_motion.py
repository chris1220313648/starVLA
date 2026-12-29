import numpy as np
import pytest

from examples.simBenchmarks.Robotwin.pim03.prepare import configure
from examples.simBenchmarks.Robotwin.train_files.pim_bbox_motion import (
    in_arm_bases, motion_answer, quantize_box, visible_boxes,
)
from starVLA.dataloader.language_action import LANGUAGE_ACTION_PROMPT
from starVLA.dataloader.pim_cot import ROBOTWIN_BOX_PROMPT
from starVLA.training.pim_cot_metrics import decode_cot


def test_clean_view_filters_grouping_and_quantization():
    pixels = [154.46, 12.35, 350.32, 126.38]
    assert quantize_box(pixels) == [241, 26, 546, 263]
    objects = dict(a=pixels, b=[0, 0, 640, 480], c=pixels, hidden=[10, 20, 30, 40], bad=[0, 0, 10, 10])
    answer = {'bbox': {'objects': {'observation.images.cam_high': objects},
                       'interaction_target': {'L': ['hidden']}}}
    meta = dict(source_alignment_status='validated', source_alignment_supervision_mask=True,
                bbox_geometry_candidates={k: dict(geometry_qc_pass=k != 'bad',
                                                   original_visibility_supervision_mask=k != 'hidden')
                                          for k in objects})
    catalog = dict.fromkeys(objects, 'box & lid')
    text, count = visible_boxes(answer, meta, catalog)
    assert count == 2
    assert text == ('<|object_ref_start|>box &amp; lid<|object_ref_end|>'
                    '<|box_start|><241><26><546><263>,<0><0><999><999><|box_end|>')
    for override in (dict(source_alignment_status='needs_review'), dict(source_alignment_supervision_mask=False)):
        assert visible_boxes(answer, dict(meta, **override), catalog) == ('', 0)
    assert visible_boxes({'bbox': {'objects': {}}}, meta, {}) == ('', 0)
    with pytest.raises(ValueError):
        quantize_box([0, 0, 650, 480])


def test_motion_world_axes_and_final_valid_gripper():
    # Calibrated home poses from the Clean EEF20 table.
    state = np.array([-.297924, -.313805, .942004, -.019999, .999800, 0, -.999800, -.019999, 0, 1,
                       .306431, -.312801, .941004, -.010000, .999950, 0, -.999950, -.010000, 0, 1])
    original = state.copy()
    base = in_arm_bases(state).reshape(2, 10)
    np.testing.assert_allclose(base[:, :3], [[.10569, -.00119, .16]] * 2, atol=1e-5)
    np.testing.assert_allclose(base[:, 3:9], [[1, 0, 0, 0, 1, 0]] * 2, atol=1e-5)
    targets = np.tile(state, (32, 1))
    targets[1, 1] += .04
    targets[1, 10] -= .03
    targets[1, 9] = .49
    targets[1, 19] = .5
    targets[1, 3:6], targets[1, 6:9] = state[6:9], -state[3:6]
    targets[2:, 0] += .75
    text = motion_answer(state, targets, np.arange(32) < 2)
    assert text == ('<motion>Left arm: move forward 4 cm, rotate counterclockwise 90 degrees, close gripper. '
                    'Right arm: move left 3 cm, open gripper</motion>')
    motion = decode_cot(text)['motion']
    assert motion['left']['rotation_deg'] == [0, 0, 90]
    assert motion['right']['position_cm'] == [0, 3, 0]
    np.testing.assert_array_equal(state, original)


def test_motion_recipe_requires_verified_coverage(tmp_path):
    idx = dict(episodes=[None]*2500, total_samples=549787, action_representation='state_rel_so3',
               action_horizon=32, cot_root='annotations', cot_profile='pim_bbox_motion', cot_file='cot.arrow',
               cot_prompt=ROBOTWIN_BOX_PROMPT, image_input_mode='multi_view', cot_eligible_frames=549787,
               bbox_stats=dict(box_frames=423529, boxes=853428, needs_review=117199))
    cfg = configure(tmp_path, tmp_path/'initial.pt', idx)
    assert cfg.framework.action_prompt == LANGUAGE_ACTION_PROMPT
    assert cfg.framework.cot_prompt == ROBOTWIN_BOX_PROMPT
    assert not cfg.trainer.drop_pretrained_lm_head and cfg.framework.cot_loss_weight == .1
    with pytest.raises(ValueError, match='coverage'):
        configure(tmp_path, tmp_path/'initial.pt', dict(idx, bbox_stats={}))
