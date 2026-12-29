"""PIM v3 label formats, aligned lookup, and action-only fallbacks."""
import json

import numpy as np
import pytest

from starVLA.dataloader.pim_cot import PIM_COT_FRAMES, PIM_COT_PROMPTS, PimCoT


@pytest.fixture
def annotated(tmp_path):
    # A retained span [10, 15) in a longer episode. The sidecar includes sparse
    # labels and a third pair that crosses the retained segment's end.
    state = np.array([0., 0., 0., 1., 0., 0., 0., 1., 0., 0.] * 2)
    actions = np.tile(state, (4, 1))
    actions[1, 11] = -0.07
    mask = np.zeros_like(actions, dtype=bool)
    mask[:2, 10:] = True
    meta = dict(fps=30, cameras={'head': 'top'}, arms=['right'])
    ep = {'episode_index': 23, 'frame_offset': 10, 'length': 5, 'videos/observation.images.top/from_timestamp': 2.}
    header = dict(episode_index=23, fps=30, length=20, training_mask=False,
                  video={'feature': 'observation.images.top', 'start': 60})
    boxes = [[i, i, 100 + i, [20., 30., 80., 90.], [200, 300, 800, 900]] for i in (10, 12, 13)]
    target = dict(arm='right', label='cup', entity='E0', uid='goal')
    pairs = [
        dict(target, target_index=0, box_index=i, box=boxes[i], mode=mode, frames=frames, xyz_m=xyz)
        for i, (mode, frames, xyz) in enumerate([
            ('future', [10, 11, 12], [[-1., 0., 1.], [-2., 0., 2.], [0.2, 0.4, 0.6]]),
            ('exact', [12], [[0.2, 0.4, 0.6]]),
            ('future', [13, 15], [[0., 0., 0.], [1., 1., 1.]]),
        ])
    ]
    records = {
        'general': dict(segments=[dict(lo=9, hi=12, caption='Pick <A> & B.'), dict(lo=12, hi=14, caption='Place.')]),
        'bbox': dict(targets=[dict(target, boxes=boxes)]),
        'bbox_point': dict(targets=[dict(target, boxes=boxes)], pairs=pairs),
    }
    (tmp_path / 'meta').mkdir()
    (tmp_path / 'meta/info.json').write_text(json.dumps({'chunks_size': 10}))
    for kind, record in records.items():
        path = tmp_path / 'cot' / kind / 'chunk-002/episode_000023.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(header, **record)))

    def read(profile, frame, allow=True):
        reader = PimCoT(profile, tmp_path, allow_legacy_false_mask=allow)
        answer = reader.labels(meta, ep, frame, state, actions, mask)
        assert answer['cot_coordinate_frame'] == PIM_COT_FRAMES[profile]
        return answer['cot']

    return read, meta, ep


BOX = '<|object_ref_start|>cup<|object_ref_end|><|box_start|><200><300><800><900><|box_end|>'
MOTION = '<motion>Right arm: move right 7 cm, close gripper</motion>'


def test_default_prompts_use_plain_text():
    for prompt in PIM_COT_PROMPTS.values():
        assert '<' not in prompt and '>' not in prompt
    for profile in ('general', 'all'):
        assert 'subtask' in PIM_COT_PROMPTS[profile]
    for profile in ('language_action', 'all'):
        assert 'motion' in PIM_COT_PROMPTS[profile]


def test_profiles_and_combined_format(annotated):
    read, _, _ = annotated
    caption = '<subtask>Pick &lt;A&gt; &amp; B.</subtask>'
    path = BOX + '<robot_right><0><500><999><549><599><649></robot>'
    assert read('general', 10) == caption
    assert read('general', 12) == '<subtask>Place.</subtask>'
    assert read('bbox', 10) == BOX
    assert read('bbox_point', 10) == path
    assert read('bbox_point', 12) == BOX + 'R:<point_3d><549><599><649></point_3d>'
    assert read('language_action', 10) == MOTION
    assert read('all', 10) == '\n'.join((caption, path, MOTION))


def test_native_multi_box_preserves_paired_instance(annotated, tmp_path):
    read, _, _ = annotated
    path = tmp_path / 'cot/bbox/chunk-002/episode_000023.json'
    record = json.loads(path.read_text())
    other = [10, 10, 110, [1., 2., 3., 4.], [10, 20, 30, 40]]
    record['targets'].extend([dict(label='cup', boxes=[other]), dict(label='plate', boxes=[other])])
    path.write_text(json.dumps(record))
    second = BOX.replace('<200><300><800><900>', '<10><20><30><40>')
    plate = second.replace('cup', 'plate')
    assert read('bbox', 10) == BOX.replace('<|box_end|>', ',<10><20><30><40><|box_end|>') + ',' + plate
    combined = read('all', 10)
    assert BOX + '<robot_right>' in combined
    assert '</robot>,' + second + ',' + plate in combined


@pytest.mark.parametrize('profile', ['language_action', 'all'])
def test_single_motion_block_for_both_arms_or_none(profile):
    reader = PimCoT(profile)
    state = np.array([0., 0., 0., 1., 0., 0., 0., 1., 0., 1.] * 2)
    args = ({'arms': ['left', 'right']}, {'length': 1}, 0, state, state[None])
    valid = np.ones((1, 20), dtype=bool)
    assert reader.labels(*args, valid)['cot'] == '<motion>Left arm: open gripper. Right arm: open gripper</motion>'
    assert reader.labels(*args, ~valid)['cot'] is None


def test_sparse_and_masked_labels_preserve_online_motion(annotated):
    read, _, ep = annotated
    assert read('bbox_point', 13) is None  # path crosses a removed frame
    assert read('bbox', 11) is None  # no nearest-neighbour boxes
    assert read('general', 14) is None
    assert read('general', 10, False) is None
    assert read('all', 10, False) == MOTION
    assert read('all', 14) == MOTION
    with pytest.raises(ValueError, match='boolean'):
        read('all', 10, 'false')
    ep['episode_index'] = 24
    assert read('bbox', 10) is None
    assert read('all', 10) == MOTION


def test_offline_alignment_checks(annotated):
    read, meta, ep = annotated
    ep['videos/observation.images.top/from_timestamp'] = 3.
    with pytest.raises(ValueError, match='offset'):
        read('bbox', 10)
    meta['cameras']['head'] = None
    assert read('bbox_point', 10) is None
    meta['fps'] = 15
    with pytest.raises(ValueError, match='timeline'):
        read('general', 10)
