"""GroundingPI coordinate reuse, rigid transforms and generated pose evaluation."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from starVLA.dataloader.pim_cot import PimCoT
from starVLA.dataloader.pim_pose import (
    POSE_FIELDS, check_pose_tokenizer, decode_pose_tokens, encode_pose_tokens, pose_targets, xyz_tokens,
)
from starVLA.training.pim_cot_metrics import cot_metrics, decode_cot, score_cot


CAMERA = [0.1546, -0.0111, 0.1904, 0.3624, -0.6082, 0.6078, -0.3596]
TOKENS = '<538><497><547><681><196><803><320>'
STATE = np.array([.3, .2, .1, 1., 0., 0., 0., 1., 0., 0.] * 2)


def test_codec_and_sign():
    assert encode_pose_tokens(CAMERA) == TOKENS
    assert encode_pose_tokens([*CAMERA[:3], *(-np.array(CAMERA[3:]))]) == TOKENS
    # Tie at w=0, 180 degrees, XYZ endpoints, and half-up rounding of zero.
    for sign in [-1, 1]:
        encoded = encode_pose_tokens([-2, 0, 2, 0, 0, sign, 0])
        assert encoded == '<0><500><999><500><500><999><500>'
    rng = np.random.default_rng(42)
    for _ in range(100):
        pose = np.r_[rng.uniform(-2, 2, 3), rng.normal(size=4)]
        encoded = encode_pose_tokens(pose)
        assert encoded.startswith(xyz_tokens(pose[:3]))
        actual = decode_pose_tokens(encoded)
        assert np.max(np.abs(actual[:3] - pose[:3])) <= 2 / 999
        assert np.linalg.norm(actual[3:]) == pytest.approx(1)
        gt = pose[3:] / np.linalg.norm(pose[3:])
        assert 2 * np.degrees(np.arccos(abs(gt @ actual[3:]))) < .24


@pytest.mark.parametrize('text', ['<500>' * 6, '<500>' * 8, '<1000>', '<01>', TOKENS + 'x', ''])
def test_decode_is_strict(text):
    with pytest.raises(ValueError):
        decode_pose_tokens(text)
    assert decode_cot('Camera:' + text)['invalid'] == {'camera': 1}


@pytest.mark.parametrize('bad', [None, [0.] * 7, [np.nan] * 7, [np.inf] * 7, [2.001] + CAMERA[1:]])
def test_missing_or_unrepresentable_camera(bad):
    with pytest.raises(ValueError):
        encode_pose_tokens(bad)
    assert not pose_targets(bad, STATE, ['left'], camera_only=True)
    assert set(pose_targets(bad, STATE, ['left'])) == {'Left_in_Base'}


def test_camera_to_base_direction_and_single_arm():
    # Camera rotated +90 degrees about z. Its +x axis is the base's +y.
    camera = [.3, .1, .1, 1., 0., 0., 1.]
    poses = pose_targets(camera, STATE, ['right'])
    assert set(poses) == {'Camera', 'Right_in_Camera', 'Right_in_Base'}
    np.testing.assert_allclose(poses['Right_in_Base'], [.3, .2, .1, 1, 0, 0, 0])
    pose = poses['Right_in_Camera']
    np.testing.assert_allclose(pose[:3], [.1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix(),
                               [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], atol=1e-12)


def test_pose_profiles_and_metrics():
    args = ({'arms': ['left', 'right']}, {'length': 2}, 0, STATE, STATE[None], np.ones((1, 20), bool))
    def sample(profile, camera=CAMERA):
        return PimCoT(profile).labels(*args, camera_in_base=camera, include_targets=True)

    assert sample('camera_pose', None)['cot'] is None
    assert sample('camera_pose')['cot'] == 'Camera:' + TOKENS
    prior = sample('all')['cot']
    assert sample('all_camera_pose')['cot'] == prior + '\nCamera:' + TOKENS
    result = sample('all_pose')
    assert result['cot'] == prior + '\n' + sample('pose')['cot']
    assert tuple(decode_cot(result['cot'])['poses']) == POSE_FIELDS
    stats, _ = score_cot(result, dict(text=result['cot'], truncated=False))
    metrics = cot_metrics(stats)
    assert metrics['camera_l2_mm'] == pytest.approx(1.19619, rel=1e-4)
    assert metrics['camera_rotation_deg'] == pytest.approx(.1320765, rel=1e-4)
    assert all(metrics[k.lower() + '_match_rate'] == 1 for k in POSE_FIELDS)
    stats, _ = score_cot(result, dict(text='Camera:' + TOKENS + '\nLeft_in_Camera:<11>', truncated=True))
    assert stats['camera_matched'] == stats['left_in_camera_invalid'] == stats['right_in_base_missing'] == 1


def test_tokenizer_must_have_native_tokens():
    class Tokenizer:
        unk_token_id = None

        def convert_tokens_to_ids(self, tokens):
            assert tokens == [f'<{i}>' for i in range(1000)]
            return list(range(123, 1123))

        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            assert text == ''.join(f'<{i}>' for i in range(1000))
            return list(range(123, 1123))

    tok = Tokenizer()
    check_pose_tokenizer(tok)
    tok.encode = lambda *a, **kw: [1, 2]
    with pytest.raises(ValueError, match='1000'):
        check_pose_tokenizer(tok)


def test_pose_manifest_view_and_row_alignment(tmp_path):
    import csv

    import pyarrow as pa
    import pyarrow.parquet as pq

    from starVLA.dataloader.pim_pose_data import prepare_head_poses, read_head_poses

    root = tmp_path / 'droid'
    source = dict(path=root, head_pose_dir=tmp_path)
    path = root / 'data/chunk-000/file-000.parquet'
    mapping = dict(source_shard=path.relative_to(tmp_path), view='head', source_video_key='observation.images.left',
                   merged_file='poses.parquet', row_group=1, extrinsics_column='pose', rows=2, start=2, stop=4)
    with (tmp_path / 'manifest.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=mapping)
        writer.writeheader()
        writer.writerow(mapping)
    poses = pa.array([[0.] * 7, [0.] * 7, CAMERA, [None] * 7], type=pa.list_(pa.float32(), 7))
    pq.write_table(pa.table({'pose': poses}), tmp_path / 'poses.parquet', row_group_size=2)

    meta = dict(root=root, cameras={'head': 'right'})
    with pytest.raises(ValueError, match='head view'):
        prepare_head_poses(source, [meta])
    meta['cameras']['head'] = 'left'
    absent = dict(root=root / 'unmapped')
    prepare_head_poses(source, [meta, absent])
    assert 'has_head_pose' not in absent
    with pytest.raises(ValueError, match='row count'):
        read_head_poses(meta, path, 3)
    with pytest.raises(ValueError, match='missing head pose mapping'):
        read_head_poses(meta, path.with_name('file-001.parquet'), 2)
    values = read_head_poses(meta, path, 2)
    np.testing.assert_allclose(values[0], CAMERA)
    assert np.isnan(values[1]).all()
