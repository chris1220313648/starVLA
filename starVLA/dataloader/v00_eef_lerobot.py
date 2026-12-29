"""Online EEF reader for unified LeRobot v3 ``*_v0_0`` fields, mixed across many datasets.

With rotation_representation=rotvector use [xyz, principal rotation vector in radians, gripper] per arm,
14 channels total, and compose deltas on SO(3) before encoding. The default retains 20 dims:
    [left xyz(3), left rot6d(6), left gripper(1), right xyz(3), right rot6d(6), right gripper(1)]
Poses are stored as xyz + quaternion (wxyz, or xyzw for agibot-beta) or xyz + extrinsic xyz
euler (RH20T) and converted when a sample is read. Rot6d uses the first two matrix columns
as in ``examples/simBenchmarks/Robotwin/robotwin_eef.eef20``. Arms a dataset
does not have are zero-filled and masked out of the action loss (``action_mask`` is (H, D)).

``delta_action`` selects the action targets:
  false (abs)           absolute poses.
  true (state_rel_so3)  every step relative to state t at the chunk start:
                        xyz_k - xyz_t and R_k @ R_t^T, as in Spatial-Forcing SLA's
                        DeltaActions with use_so3_rpy. Grippers stay absolute.

Normalization (``dataset_statistics.json`` stores per-dim ``norm_low/norm_high/norm_clip``):
``quantile`` maps q01/q99 to -1/+1 and clips at ±2 for all state and action dimensions. The default ``legacy``
uses these bounds only for relative xyz and rotation. Absolute rot6d stays raw. All other fields use min-max.

A data version (``data_root_dir``, one directory per version) can be prepared offline or at launch.
The three preparation commands are:
  ``plan``      (node 0) lists the configured sources' sub-datasets into ``plan.json`` in a work directory;
  ``build``     (every node, --shard/--num-shards, many processes per node) rebuilds each sub-dataset's
                episode table, extracts its state/action columns and episode table into
                ``data_root_dir/lowdim`` (see ``LOWDIM_DIR``) and computes its statistics;
  ``finalize``  (node 0) writes ``index.json``, one global ``dataset_statistics.json`` and ``lowdim/COMPLETE``.
Full histograms cover all episodes or, with training_anchors, only eligible training starts.
Numerical episode limits retain legacy sampling.
During a rebuild, a file is only rewritten when its content differs, so an unchanged
version keeps its file times and node copies of it copy nothing. Training reads a sample's few
low-dim rows by memory map; only videos are read from the original files. A source whose
meta/episodes lacks video offsets can set ``episode_source``: ``rebuild`` (episodes concatenated in
order in the mp4 files; every file boundary must land on an episode boundary) or a backup-metadata
join (see ``join_episode_table``).

Sampling: weighted_without_replacement assigns global batch slots by weight * valid frames
and traverses each source's shuffled frames before repeating. Older configs default to
independent weighted draws with replacement.
"""
import argparse
import bisect
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import json
import logging
import os
from pathlib import Path
import pickle
import re
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

ARMS = ('left', 'right')
DIM = 20
ROTVEC_DIM = 14  # Two arms, each with xyz, rotation vector and gripper.
ROTATION_DIMS = [*range(3, 9), *range(13, 19)]
EPS = 1e-6
INDEX_VERSION = 'v00_eef20_rot6d_v3'
XYZ_DIMS = [0, 1, 2, 10, 11, 12]
QUANTILE_CLIP = 2.0
QUANTILE_ROWS_PER_SUBSET = 2048  # random rows per sub-dataset kept for the weighted q01/q99
ACTION_REPRESENTATIONS = ('abs', 'state_rel_so3')
VIEWS = ('head', 'left', 'right')
# Ordered candidates per composite slot; the first video key present in a sub-dataset wins.
DEFAULT_CAMERAS = {'head': ['head', 'cam_front_head_rgb', 'cam_left_head_rgb', 'cam_high_left_rgb'],
                   'left': ['left'], 'right': ['right']}
SKIP_DIRS = {'data', 'videos', 'meta', 'metadata_audit'}
INVALID_TASKS = {'', 'not provided'}


def field(kind, arm, part):
    prefix = 'observation_v0_0.state' if kind == 'state' else 'action_v0_0'
    return f'{prefix}.eef.{arm}.pose.ee.armbase' if part == 'pose' else f'{prefix}.gripper.{arm}.position'


def pose_layout(feature):
    names = [str(n).split('.')[-1].lower() for n in (feature.get('names') or [])]
    shape = list(feature['shape'])
    if shape == [7] and names[3:] in (['qw', 'qx', 'qy', 'qz'], ['w', 'x', 'y', 'z']):
        return 'quat_wxyz'
    if shape == [7] and names[3:] in (['qx', 'qy', 'qz', 'qw'], ['x', 'y', 'z', 'w']):
        return 'quat_xyzw'
    if shape == [6] and names == ['x', 'y', 'z', 'rx', 'ry', 'rz']:
        return 'euler_xyz'
    if shape == [6] and all(n.startswith('delta_') for n in names):
        return 'delta'
    raise ValueError(f'Unsupported pose layout: shape={shape} names={names}')


def _pose_rotation(pose, layout):
    pose = np.asarray(pose, dtype=np.float64)
    if not np.isfinite(pose).all():
        raise ValueError('Non-finite pose')
    if layout == 'quat_wxyz':
        rotation = Rotation.from_quat(pose[:, [4, 5, 6, 3]])  # scipy expects xyzw
    elif layout == 'quat_xyzw':
        rotation = Rotation.from_quat(pose[:, 3:7])
    elif layout == 'euler_xyz':
        rotation = Rotation.from_euler('xyz', pose[:, 3:6])  # lowercase = extrinsic
    else:
        raise ValueError(f'Cannot convert pose layout {layout}')
    return pose[:, :3], rotation


def pose_to_xyz_rot6d(pose, layout):
    xyz, rotation = _pose_rotation(pose, layout)
    return np.concatenate((xyz, matrix_to_rot6d(rotation.as_matrix())), axis=1)


def pose_to_xyz_rotvec(pose, layout):
    xyz, rotation = _pose_rotation(pose, layout)
    return np.concatenate((xyz, rotation.as_rotvec()), axis=1)


def matrix_to_rot6d(matrix):
    """(..., 3, 3) -> (..., 6): first column, then second column."""
    return np.concatenate((matrix[..., :, 0], matrix[..., :, 1]), axis=-1)


def rot6d_to_matrix(rot6d):
    """(..., 6) -> (..., 3, 3) by Gram-Schmidt, so non-orthonormal predictions are accepted."""
    a, b = rot6d[..., :3], rot6d[..., 3:6]
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), EPS)
    b = b - np.sum(a * b, axis=-1, keepdims=True) * a
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), EPS)
    return np.stack((a, b, np.cross(a, b)), axis=-1)


def _compose_rotvec(action, state, arms, *, inverse):
    """Broadcast one current state across the horizon, never across arms."""
    out = np.array(action, dtype=np.float64, copy=True)
    state = np.asarray(state, dtype=np.float64)
    if state.shape[-1] != ROTVEC_DIM or out.shape[-1] != ROTVEC_DIM:
        raise ValueError('Expected paired 14-D poses')
    for arm in arms:
        o = ARMS.index(arm) * 7
        xyz = slice(o, o + 3)
        rv = slice(o + 3, o + 6)
        out[..., xyz] += state[..., xyz] if inverse else -state[..., xyz]
        target = out[..., rv]
        if target.size:
            ref = state[..., rv]
            if ref.size != 3:
                ref = np.broadcast_to(ref, target.shape)
            base = Rotation.from_rotvec(ref.reshape(-1, 3).copy())
            delta = Rotation.from_rotvec(target.reshape(-1, 3)) * (base if inverse else base.inv())
            out[..., rv] = delta.as_rotvec().reshape(target.shape)
    return out


def state_rel_rotvec_to_abs(action, state, arms=ARMS):
    """Reconstruct unnormalized absolute targets via Exp(delta) @ R_state."""
    return _compose_rotvec(action, state, arms, inverse=True)


def abs_to_state_rel_so3(action, state, arms):
    """Relative xyz and R_target @ R_state.T for each arm. Grippers stay absolute."""
    if action.shape[-1] == ROTVEC_DIM:
        return _compose_rotvec(action, state, arms, inverse=False)
    out = np.array(action, dtype=np.float64, copy=True)
    for arm in arms:
        o = 0 if arm == 'left' else 10
        out[..., o:o + 3] -= state[..., o:o + 3]
        reference = rot6d_to_matrix(np.broadcast_to(state[..., o + 3:o + 9], out[..., o + 3:o + 9].shape))
        out[..., o + 3:o + 9] = matrix_to_rot6d(rot6d_to_matrix(out[..., o + 3:o + 9]) @ np.swapaxes(reference, -1, -2))
    return out


VIEW_LABELS = {'head': 'Head View', 'left': 'Left-Wrist View', 'right': 'Right-Wrist View'}
# Text placed right before each image. Follows Qwen's add_vision_id ('Picture N: ') with the view
# name added, as suggested by a Qwen contributor for multi-camera input (QwenLM/Qwen3-VL#2002).
DEFAULT_IMAGE_LABEL_FORMAT = 'Picture {index} ({view}): '
IMAGE_INPUT_MODES = ('composite', 'multi_view')


def resize_to_grid(image, factor=28, max_pixels=50176, min_pixels=4 * 28 * 28):
    """Xiaomi-Robotics-1 ``resize_image`` rule: keep the aspect ratio, snap both sides to
    multiples of ``factor``, then shrink (floor) to fit ``max_pixels`` or grow (ceil) to
    ``min_pixels``. factor 28 = GroundingPI patch 14 x 2x2 merge, so max_pixels / 28**2 is the
    per-view token budget (50176 -> at most 64 tokens)."""
    import math
    width, height = image.size
    new_height = max(factor, round(height / factor) * factor)
    new_width = max(factor, round(width / factor) * factor)
    if new_height * new_width > max_pixels:
        scale = math.sqrt(height * width / max_pixels)
        new_height = max(factor, math.floor(height / scale / factor) * factor)
        new_width = max(factor, math.floor(width / scale / factor) * factor)
    elif new_height * new_width < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        new_height = math.ceil(height * scale / factor) * factor
        new_width = math.ceil(width * scale / factor) * factor
    return image.resize((new_width, new_height), Image.Resampling.BILINEAR)


def compose_image(images):
    """Head on the top 320x256, left/right wrist 160x128 each at the bottom (None -> black)."""
    canvas = Image.new('RGB', (320, 384))
    for image, size, position in zip(images, ((320, 256), (160, 128), (160, 128)), ((0, 0), (0, 256), (160, 256))):
        if image is not None:
            canvas.paste(Image.fromarray(image).convert('RGB').resize(size, Image.Resampling.BILINEAR), position)
    return canvas


def normalize(values, stats):
    """Map [norm_low, norm_high] to [-1, 1] per dim, then clip to +-norm_clip."""
    lo, hi = np.asarray(stats['norm_low'], dtype=np.float32), np.asarray(stats['norm_high'], dtype=np.float32)
    bound = np.asarray(stats['norm_clip'], dtype=np.float32)
    return np.clip(2 * (values - lo) / np.maximum(hi - lo, EPS) - 1, -bound, bound).astype(np.float32)


def encode_past_actions(history, state, arms, action_stats, horizon, representation):
    """Match the EEF targets' coordinates and normalization using only executed commands."""
    dim = len(action_stats['norm_low'])
    width = dim // len(ARMS)
    state = np.asarray(state, dtype=np.float64)
    history = np.asarray(history, dtype=np.float64)
    if history.shape == (0,):  # An explicit empty list starts a new episode.
        history = history.reshape(0, dim)
    if dim not in (ROTVEC_DIM, DIM) or state.shape != (dim,) or history.ndim != 2 or history.shape[1] != dim:
        raise ValueError(f'Expected EEF history (K, {dim}) and current state ({dim},)')
    if not arms or len(set(arms)) != len(arms) or any(arm not in ARMS for arm in arms):
        raise ValueError('Expected distinct EEF arms from left and right')
    if not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError('Expected a positive history horizon')
    history = history[-horizon:] if len(history) else state[None]
    if not np.isfinite(history).all() or not np.isfinite(state).all():
        raise ValueError('Non-finite action history or current state')
    if representation == 'state_rel_so3':
        history = abs_to_state_rel_so3(history, state, arms)
    elif representation != 'abs':
        raise ValueError(f'Unsupported EEF representation: {representation}')
    present = np.repeat([a in arms for a in ARMS], width)
    noise_mask = present.copy()
    noise_mask[width - 1::width] = False  # Grippers retain their historical values.
    past = normalize(history, action_stats)
    past[:, ~present] = 0
    if len(past) < horizon:
        past = np.pad(past, ((horizon - len(past), 0), (0, 0)), mode='edge')
    return dict(past_actions=past, action_present=present, action_noise_mask=noise_mask)


def norm_bounds(stat, quantile_dims):
    """Map quantile dimensions using q01/q99 and allow tails up to ±2.

    Other dimensions keep the legacy min-max or raw rot6d bounds and clip at ±1.
    """
    low, high = np.array(stat['min'], np.float64), np.array(stat['max'], np.float64)
    dim = len(low)
    clip = np.ones(dim)
    if dim not in (DIM, ROTVEC_DIM):
        raise ValueError(f'Unsupported EEF dimension {dim}')
    raw_dims = ROTATION_DIMS if dim == DIM else []
    low[raw_dims], high[raw_dims] = -1.0, 1.0
    if len(quantile_dims):
        low[quantile_dims] = np.asarray(stat['q01'])[quantile_dims]
        high[quantile_dims] = np.asarray(stat['q99'])[quantile_dims]
        clip[quantile_dims] = QUANTILE_CLIP
    return dict(norm_low=low.tolist(), norm_high=high.tolist(), norm_clip=clip.tolist(),
                norm_mode=['quantile' if d in quantile_dims else ('rot6d_raw' if d in raw_dims else 'minmax')
                           for d in range(dim)])


def apply_normalization(stats, representation, normalization):
    """Derive effective bounds from raw statistics for both preparation and training."""
    for key in ('state', 'action'):
        dim = len(stats[key]['min'])
        if normalization == 'quantile':
            dims = list(range(dim))
        elif key == 'action' and representation == 'state_rel_so3':
            dims = XYZ_DIMS + ROTATION_DIMS if dim == DIM else [*range(6), *range(7, 13)]
        else:
            dims = []
        stats[key].update(norm_bounds(stats[key], dims))


def weighted_quantiles(values, weights, qs):
    """Per-column weighted quantiles of (N, D) values with (N,) weights."""
    out = np.empty((len(qs), values.shape[1]))
    for d in range(values.shape[1]):
        order = np.argsort(values[:, d])
        cdf = np.cumsum(weights[order])
        out[:, d] = np.interp(np.asarray(qs) * cdf[-1], cdf, values[order, d])
    return out


def decode_frame(path, timestamp):
    """Decode the frame nearest to ``timestamp`` seconds.

    Single-threaded on purpose: with FFmpeg's automatic thread count, AV1 (dav1d) decoder
    threads are not released when the container closes, and data workers leak thousands of
    threads until allocation fails. One thread is also faster for a single 360p frame.
    """
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        time_base = float(stream.time_base)
        container.seek(int(timestamp / time_base), stream=stream, backward=True, any_frame=False)
        frames, best = container.decode(stream), None
        try:
            for item in frames:
                current = float(item.pts * time_base)
                if best is None or abs(current - timestamp) < best[0]:
                    best = (abs(current - timestamp), item)
                if current > timestamp:
                    break
        finally:
            frames.close()
        if best is None or best[0] > 1.0:
            raise ValueError(f'No frame near {timestamp:.3f}s in {path}')
        return best[1].to_ndarray(format='rgb24')


class VideoSampleError(RuntimeError):
    """A video failure already reported with its sample context; the mixture may retry."""


class VideoReader:
    """Versioned exclusions and rate-limited codec diagnostics, local to each data worker."""
    def __init__(self, manifest=None):
        self.files = {}
        if manifest:
            path = Path(manifest)
            if not path.is_absolute():
                path = Path(__file__).resolve().parents[2] / path
            doc = json.loads(path.read_text())
            if doc.get('version') != 1 or not isinstance(doc.get('files'), dict):
                raise ValueError(f'Invalid video range manifest: {path}')
            for name, data in doc['files'].items():
                ranges = data['ranges']
                if (not Path(name).is_absolute() or not isinstance(data['size'], int)
                        or not isinstance(data['mtime_ns'], int) or not isinstance(ranges, list)
                        or any(not (0 <= lo <= hi < float('inf')) for lo, hi in ranges)):
                    raise ValueError(f'Invalid video range entry: {name}')
            self.files = doc['files']
        self.pid = None
        self.counts = {}

    @staticmethod
    def matches(path, rule):
        # A replaced/repaired file is tried normally.
        try:
            st = Path(path).stat()
        except FileNotFoundError:
            return False
        return (st.st_size, st.st_mtime_ns) == (rule['size'], rule['mtime_ns'])

    def excluded(self, path, timestamp):
        rule = self.files.get(str(path))
        if not rule or not any(lo <= timestamp <= hi for lo, hi in rule['ranges']):
            return False
        return self.matches(path, rule)

    def report(self, severity, key, increment, detail, context):
        """Log the first occurrence of each key with its detail, then a running count every 5 minutes."""
        context = ' '.join(f'{name}={value}' for name, value in context.items())
        count, last = self.counts.get(key, (0, 0.0))
        now = time.monotonic()
        total = count + increment
        if not count or now - last >= 300:
            logger.log(severity, 'V00 video %s kind=%s count=%d %s%s',
                       'first' if not count else 'summary', key[0], total, context,
                       f' detail={detail}' if not count else '')
            last = now
        self.counts[key] = (total, last)

    def read(self, path, timestamp, view, *, source, index, attempt):
        import av
        if self.pid != os.getpid():
            # Install PyAV's FFmpeg callback even when another library selected stderr output.
            level = av.logging.get_level()
            av.logging.set_level(av.logging.WARNING if level is None else max(av.logging.ERROR, level))
            self.pid, self.counts = os.getpid(), {}

        def context():
            return dict(source=source, path=str(path), view=view, time=float(timestamp),
                        rank=os.environ.get('RANK', 'standalone'), pid=self.pid, index=int(index),
                        attempt=attempt, max_attempts=20)

        try:
            if self.excluded(path, timestamp):
                self.report(logging.WARNING, ('verified_range', path), 1, 'matched file version and timestamp', context())
                raise VideoSampleError(f'Verified unreadable frame: {context()}')
            # The decoder runs on this thread (thread_count=1). Capturing at the FFmpeg callback
            # avoids sending thousands of records through the rank's Python/Rich log handlers.
            with av.logging.Capture(local=True) as native:
                try:
                    return decode_frame(path, timestamp)
                finally:
                    if native:
                        self.report_native(av, native, context())
        except VideoSampleError:
            raise
        except Exception as exc:
            ctx = context()
            message = ' '.join(f'{name}={value}' for name, value in ctx.items())
            native_error = getattr(exc, 'log', None)
            kind = self.obu_kind(av, *native_error) if isinstance(native_error, tuple) and len(native_error) == 3 else None
            if isinstance(exc, ValueError) and str(exc).startswith('No frame near '):
                kind = 'missing_frame'
            if kind:
                self.report(logging.WARNING, ('decode_' + kind, path), 1, repr(exc), ctx)
            else:
                key = ('other_failure', path)
                count = self.counts.get(key, (0, 0))[0] + 1
                self.counts[key] = (count, 0)
                logger.warning('V00 video failed count=%d %s detail=%r', count, message, exc)
            raise VideoSampleError(f'Could not decode frame: {message}: {exc}') from exc

    @staticmethod
    def obu_kind(av, level, name, message):
        if level == av.logging.ERROR and name == 'libdav1d':
            text = message.strip().split(' (repeated ', 1)[0].strip()
            if re.fullmatch(r'Unknown OBU type \d+ of size \d+', text):
                return 'unknown_obu'
            if text == 'Error parsing OBU data':
                return 'invalid_obu'
        return None

    def report_native(self, av, records, context):
        seen = {}
        # FFmpeg can emit this parser triplet alongside a dav1d OBU diagnostic.
        # Preserve an unrelated parser error, a fatal error, or an unknown native message verbatim.
        av1_issue = any(self.obu_kind(av, *entry) for entry in records)
        for level, name, message in records:
            kind = self.obu_kind(av, level, name, message)
            if not kind and av1_issue and name == 'NULL' and level == av.logging.ERROR:
                kind = {'zero_bit out of range: 1, but must be in [0,0].': 'av1_zero_bit',
                        'Failed to read unit 0 (type 6).': 'av1_read_unit',
                        'Failed to parse temporal unit.': 'av1_temporal_unit'}.get(message.strip())
            if kind:
                count, first = seen.get(kind, (0, message.strip()))
                seen[kind] = (count + 1, first)
            else:
                logging.getLogger('libav.' + (name or 'generic')).log(av.logging.adapt_level(level), '%s', message.strip())
        for kind, (count, detail) in seen.items():
            self.report(logging.ERROR, (kind,), count, detail, context)


def find_roots(path):
    """Every directory holding meta/info.json; data/, videos/ and metadata_audit/ copies are skipped."""
    roots = []
    for current, dirs, files in os.walk(path):
        if Path(current).name == 'meta':
            if 'info.json' in files:
                roots.append(Path(current).parent)
            dirs[:] = []
            continue
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS - {'meta'})
    return sorted(roots)


def inspect_subset(root, cameras):
    """Read info.json and decide arms, pose layouts, action source and camera slots."""
    info = json.loads((root / 'meta/info.json').read_text())
    features = info['features']
    arms = [arm for arm in ARMS if all(field(k, arm, p) in features for k in ('state', 'action') for p in ('pose', 'gripper'))]
    if not arms:
        raise ValueError(f'No complete v0_0 arm fields: {root}')
    state_layouts = {pose_layout(features[field('state', arm, 'pose')]) for arm in arms}
    action_layouts = {pose_layout(features[field('action', arm, 'pose')]) for arm in arms}
    if len(state_layouts) != 1 or len(action_layouts) != 1:
        raise ValueError(f'Inconsistent v0_0 pose layouts across arms: {root}')
    state_layout, action_layout = state_layouts.pop(), action_layouts.pop()
    # Delta actions (RH20T) are replaced by the next absolute state pose.
    action_source = 'next_state' if action_layout == 'delta' else 'action'
    if state_layout == 'delta' or (action_source == 'action' and action_layout != state_layout):
        raise ValueError(f'Unsupported state/action pose layouts {state_layout}/{action_layout}: {root}')
    videos = {k.removeprefix('observation.images.') for k, v in features.items() if v.get('dtype') == 'video'}
    slots = {view: next((c for c in cameras.get(view, DEFAULT_CAMERAS[view]) if c in videos), None) for view in VIEWS}
    if not any(slots.values()):
        raise ValueError(f'No usable camera ({sorted(videos)}): {root}')
    return dict(root=str(root), fps=float(info['fps']), robot_type=info.get('robot_type'), arms=arms,
                expected_frames=int(info.get('total_frames') or 0),
                state_layout=state_layout, action_source=action_source,
                cameras=slots, data_path=info['data_path'], video_path=info['video_path'])


EPISODE_COLUMNS = ['episode_index', 'length', 'data/chunk_index', 'data/file_index', 'tasks']
VIDEO_FIELDS = ('chunk_index', 'file_index', 'from_timestamp')


def video_columns(cams):
    return [f'videos/observation.images.{cam}/{k}' for cam in cams for k in VIDEO_FIELDS]


def used_cameras(meta):
    return sorted({c for c in meta['cameras'].values() if c})


def read_episode_meta(root, columns):
    files = sorted((Path(root) / 'meta/episodes').rglob('*.parquet'))
    import pyarrow.parquet as pq
    missing = [c for c in columns if c not in pq.read_schema(files[0]).names] if files else columns
    if missing:
        raise ValueError(f'{root}: meta/episodes lacks {missing}; set episode_source for this source')
    return pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)


def episode_table(meta):
    spec = meta.get('episode_source', 'meta')
    if spec == 'meta':
        table = read_episode_meta(meta['root'], EPISODE_COLUMNS + video_columns(used_cameras(meta)))
    elif spec == 'rebuild':
        table = rebuild_episode_table(meta)
    else:
        table = join_episode_table(meta, spec)
    table = table.sort_values('episode_index')
    return table[table['length'] > 1].reset_index(drop=True)


def _chunk_file(path):
    """(chunk_index, file_index) from .../chunk-XXX/file-YYY.ext."""
    return int(path.parent.name.split('-')[-1]), int(path.stem.split('-')[-1])


def _task_texts(root):
    tasks = pd.read_parquet(Path(root) / 'meta/tasks.parquet')
    if 'task' not in tasks.columns:
        tasks = tasks.rename_axis('task').reset_index()
    return dict(zip(tasks['task_index'].astype(int), tasks['task'].astype(str)))


def _video_frame_count(path, fps):
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.frames:
            return int(stream.frames)
        return int(round(float(stream.duration * stream.time_base) * fps))


class VideoAlignmentError(ValueError):
    """A dataset with incompatible video boundaries cannot be indexed safely."""


def rebuild_episode_table(meta):
    """Episode table for a LeRobot v3 root without meta/episodes.

    Episodes are taken from the data parquet; their video offsets assume episodes are
    concatenated in episode order across each camera's mp4 files. That assumption is checked:
    the mp4 frame counts must sum to the data frames and every file boundary must coincide
    with an episode boundary, otherwise the sub-dataset is rejected.
    """
    root = Path(meta['root'])
    parts = []
    for path in sorted((root / 'data').rglob('*.parquet')):
        frame = pd.read_parquet(path, columns=['episode_index', 'frame_index', 'task_index'])
        groups = frame.groupby('episode_index', sort=False)
        part = groups.agg(length=('frame_index', 'size'), task_index=('task_index', 'first'),
                          first_frame=('frame_index', 'min')).reset_index()
        part['data/chunk_index'], part['data/file_index'] = _chunk_file(path)
        parts.append(part)
    table = pd.concat(parts, ignore_index=True).sort_values('episode_index').reset_index(drop=True)
    if table['episode_index'].duplicated().any() or (table['first_frame'] != 0).any():
        raise ValueError(f'{root}: episodes split across data files or not starting at frame 0')
    texts = _task_texts(root)
    table['tasks'] = [[texts[int(t)]] for t in table['task_index']]
    lengths = table['length'].to_numpy()
    ends = np.cumsum(lengths)
    starts = ends - lengths
    for cam in used_cameras(meta):
        files = sorted((root / 'videos' / f'observation.images.{cam}').rglob('*.mp4'), key=_chunk_file)
        counts = np.array([_video_frame_count(f, meta['fps']) for f in files])
        bounds = np.cumsum(counts)
        if not len(files) or bounds[-1] != ends[-1] or not set(bounds.tolist()) <= set(ends.tolist()):
            raise VideoAlignmentError(f'{root}: {cam} mp4 frame counts do not align with episode boundaries')
        which = np.searchsorted(bounds, starts, side='right')
        prefix = f'videos/observation.images.{cam}/'
        table[prefix + 'chunk_index'] = [_chunk_file(files[i])[0] for i in which]
        table[prefix + 'file_index'] = [_chunk_file(files[i])[1] for i in which]
        table[prefix + 'from_timestamp'] = (starts - (bounds[which] - counts[which])) / meta['fps']
    return table[EPISODE_COLUMNS + video_columns(used_cameras(meta))]


def join_episode_table(meta, spec):
    """Episode table whose video offsets come from another metadata copy.

    ``spec``: ``backup_episodes`` (a meta/episodes dir holding the video columns),
    ``episode_map`` (parquet relative to the sub-dataset root with episode_index ->
    source_episode_index and source_global_from) and ``video_keys`` ({our camera: backup key}).
    Lengths and global offsets must agree for every episode.
    """
    root = Path(meta['root'])
    own = read_episode_meta(root, EPISODE_COLUMNS)
    mapping = pd.read_parquet(root / spec['episode_map'], columns=['episode_index', 'source_episode_index', 'source_global_from'])
    keys = {cam: spec['video_keys'][cam] for cam in used_cameras(meta)}
    backup_columns = ['episode_index', 'length', 'dataset_from_index'] + video_columns(keys.values())
    backup = pd.concat([pd.read_parquet(f, columns=backup_columns)
                        for f in sorted(Path(spec['backup_episodes']).rglob('*.parquet'))], ignore_index=True)
    backup = backup.rename(columns={'episode_index': 'source_episode_index', 'length': 'backup_length',
                                    'dataset_from_index': 'backup_from',
                                    **{f'videos/observation.images.{src}/{k}': f'videos/observation.images.{cam}/{k}'
                                       for cam, src in keys.items() for k in VIDEO_FIELDS}})
    table = own.merge(mapping, on='episode_index', validate='one_to_one').merge(
        backup, on='source_episode_index', validate='one_to_one')
    if len(table) != len(own) or (table['length'] != table['backup_length']).any() or \
            (table['source_global_from'] != table['backup_from']).any():
        raise ValueError(f'{root}: backup episode metadata does not match')
    return table[EPISODE_COLUMNS + video_columns(used_cameras(meta))]


# --- Extracted low-dim copy --------------------------------------------------------------------
# Reading a sample from the original files costs ~17 MB from shared storage (the needed columns of
# a whole parquet shard plus the sub-dataset's meta/episodes), which caps multi-node training on
# the full mix. ``build`` writes, per sub-dataset of the version:
#   <key>.npy           (frames, sum of column widths) raw state/action columns in the original
#                       dtype, episodes concatenated in episode-table order (row = subset frame)
#   <key>.episodes.npz  the episode table (lengths, video offsets, task texts by id)
# into ``data_root_dir/lowdim``; ``finalize`` then writes ``lowdim/COMPLETE`` and training
# reads only the ~horizon rows of a sample through a memory map. Values are unchanged.
LOWDIM_DIR = 'lowdim'


def lowdim_columns(meta):
    return [field(k, arm, p) for arm in meta['arms'] for k in ('state', 'action') for p in ('pose', 'gripper')]


def lowdim_paths(meta, lowdim_dir):
    key = hashlib.sha1(meta['root'].encode()).hexdigest()[:16]
    return Path(lowdim_dir) / f'{key}.npy', Path(lowdim_dir) / f'{key}.episodes.npz'


def _task_text_arrays(texts):
    """Unique task texts as one UTF-8 byte blob + offsets (a numpy str array pads every text to the
    longest one, x4 bytes, which made episode tables of many-task datasets tens of MB)."""
    encoded = [t.encode('utf-8') for t in texts]
    return dict(task_blob=np.frombuffer(b''.join(encoded), np.uint8).copy(),
                task_text_offsets=np.cumsum([0, *map(len, encoded)]).astype(np.int64))


def _task_texts_from(d):
    blob, offsets = d['task_blob'].tobytes(), d['task_text_offsets']
    return [blob[a:b].decode('utf-8') for a, b in zip(offsets[:-1], offsets[1:])]


def _column_2d(column):
    """Arrow column (scalar, list or fixed-size list) -> (rows, width) numpy array."""
    import pyarrow as pa
    arr = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    if arr.null_count:
        raise ValueError('null values')
    if pa.types.is_fixed_size_list(arr.type):
        width = arr.type.list_size
    elif pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type):
        lengths = np.diff(np.asarray(arr.offsets))
        width = int(lengths[0]) if len(lengths) else 0
        if (lengths != width).any():
            raise ValueError('ragged list column')
    else:
        return arr.to_numpy(zero_copy_only=False).reshape(-1, 1)
    values = arr.flatten()
    if values.null_count:
        raise ValueError('null list items')
    return values.to_numpy(zero_copy_only=False).reshape(len(arr), width)


def lowdim_arrays(meta, threads=8):
    """The compact copy of one sub-dataset (see LOWDIM_DIR) in memory: (low-dim rows, episode-table arrays)."""
    import pyarrow.parquet as pq
    table = episode_table(meta)
    lengths = table['length'].to_numpy().astype(np.int64)
    starts = np.concatenate(([0], np.cumsum(lengths)[:-1])).astype(np.int64)
    episode_ids = table['episode_index'].to_numpy().astype(np.int64)
    columns, root = lowdim_columns(meta), Path(meta['root'])
    by_file = {}
    for e, (chunk, file) in enumerate(zip(table['data/chunk_index'], table['data/file_index'])):
        by_file.setdefault((int(chunk), int(file)), []).append(e)

    def read(key):
        path = root / meta['data_path'].format(chunk_index=key[0], file_index=key[1])
        data = pq.read_table(path, columns=['episode_index', 'frame_index', *columns])
        return (path, data.column('episode_index').to_numpy(), data.column('frame_index').to_numpy(),
                {c: _column_2d(data.column(c)) for c in columns})

    keys = list(by_file)
    first = read(keys[0])
    widths = [first[3][c].shape[1] for c in columns]
    dtypes = [first[3][c].dtype for c in columns]
    dtype = np.float64 if any(d == np.float64 for d in dtypes) else np.float32
    offsets = np.cumsum([0, *widths])
    out = np.empty((int(lengths.sum()), int(offsets[-1])), dtype)

    def fill(key, loaded=None):
        path, eps, frames, cols = loaded or read(key)
        for c, w, d in zip(columns, widths, dtypes):
            if cols[c].shape[1] != w or cols[c].dtype != d:
                raise ValueError(f'{path}: {c} is {cols[c].dtype}[{cols[c].shape[1]}], first shard {d}[{w}]')
        groups = pd.DataFrame({'e': eps}).groupby('e', sort=False).indices
        for e in by_file[key]:
            n, pos = int(lengths[e]), groups.get(episode_ids[e])
            if pos is None or len(pos) != n or not np.array_equal(frames[pos], np.arange(n)):
                raise ValueError(f'Episode {episode_ids[e]} rows missing, split or not contiguous: {path}')
            for c, o, w in zip(columns, offsets[:-1], widths):
                out[starts[e]:starts[e] + n, o:o + w] = cols[c][pos]

    fill(keys[0], first)
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(fill, keys[1:]))

    cams = used_cameras(meta)
    arrays = dict(episode_index=episode_ids, length=lengths, cams=np.array(cams, dtype=str),
                  columns=np.array(columns, dtype=str), widths=np.array(widths, np.int64))
    for i, cam in enumerate(cams):
        prefix = f'videos/observation.images.{cam}/'
        arrays[f'v{i}_chunk'] = table[prefix + 'chunk_index'].to_numpy().astype(np.int64)
        arrays[f'v{i}_file'] = table[prefix + 'file_index'].to_numpy().astype(np.int64)
        arrays[f'v{i}_from'] = table[prefix + 'from_timestamp'].to_numpy().astype(np.float64)
    texts, ids, task_offsets = {}, [], [0]
    for tasks in table['tasks']:
        ids.extend(texts.setdefault(str(t), len(texts)) for t in np.atleast_1d(tasks).tolist())
        task_offsets.append(len(ids))
    arrays.update(_task_text_arrays(list(texts)), task_ids=np.array(ids, np.int64),
                  task_offsets=np.array(task_offsets, np.int64))
    return out, arrays


def _same_array(a, b):
    """Bitwise equal (NaN-safe; works for memory maps and string arrays without copying)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return np.array_equal(np.ascontiguousarray(a).reshape(-1).view(np.uint8),
                          np.ascontiguousarray(b).reshape(-1).view(np.uint8))


def write_lowdim(meta, lowdim_dir, data, arrays):
    """Write one sub-dataset's compact copy unless its files already hold exactly these values.
    Returns whether anything was written; unchanged files keep their mtime, so node copies skip them."""
    npy_path, npz_path = lowdim_paths(meta, lowdim_dir)
    try:
        with np.load(npz_path) as z:
            same = set(z.files) == set(arrays) and all(_same_array(z[k], v) for k, v in arrays.items())
        same = same and _same_array(np.load(npy_path, mmap_mode='r'), data)
    except Exception:  # missing or unreadable: write it
        same = False
    if same:
        return False
    # The version is incomplete from the first changed file until ``finalize`` writes COMPLETE again.
    (Path(lowdim_dir) / 'COMPLETE').unlink(missing_ok=True)
    npy_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = npy_path.with_name(f'{npy_path.stem}.{os.getpid()}.tmp.npy')
    np.save(tmp, data)
    os.replace(tmp, npy_path)
    tmp = npz_path.with_name(f'{npz_path.name}.{os.getpid()}.tmp')
    with open(tmp, 'wb') as f:
        np.savez(f, **arrays)
    os.replace(tmp, npz_path)
    return True


def load_lowdim(meta, lowdim_dir):
    """(episode table, memory-mapped low-dim array, {column: (offset, width)}) of one sub-dataset."""
    npy_path, npz_path = lowdim_paths(meta, lowdim_dir)
    with np.load(npz_path) as z:
        d = {k: z[k] for k in z.files if k != 'train_mask'}
    cams, columns = d['cams'].tolist(), d['columns'].tolist()
    if cams != used_cameras(meta) or columns != lowdim_columns(meta):
        raise ValueError(f'{npz_path} does not match the index entry of {meta["root"]}; re-extract')
    texts, ids, offs = _task_texts_from(d), d['task_ids'], d['task_offsets']
    table = {'episode_index': d['episode_index'], 'length': d['length'],
             'tasks': [[texts[i] for i in ids[offs[k]:offs[k + 1]]] for k in range(len(offs) - 1)]}
    for key in ('frame_offset', 'natural_end'):
        if key in d:
            table[key] = d[key]
    for i, cam in enumerate(cams):
        prefix = f'videos/observation.images.{cam}/'
        table[prefix + 'chunk_index'], table[prefix + 'file_index'] = d[f'v{i}_chunk'], d[f'v{i}_file']
        table[prefix + 'from_timestamp'] = d[f'v{i}_from']
    episodes = pd.DataFrame(table)
    lowdim = np.load(npy_path, mmap_mode='r')
    if lowdim.shape[0] != int(d['length'].sum()):
        raise ValueError(f'{npy_path}: {lowdim.shape[0]} rows, episodes have {int(d["length"].sum())} frames')
    offsets = np.cumsum([0, *d['widths'].tolist()])
    return episodes, lowdim, {c: (int(o), int(w)) for c, o, w in zip(columns, offsets[:-1], d['widths'].tolist())}


class Subset:
    """One LeRobot v3 root, read from its extracted compact copy (see ``lowdim_arrays``); only
    videos come from the original files."""
    def __init__(self, meta, lowdim_dir, max_episodes=None, *, rotvec=False):
        self.rotvec = rotvec
        self.meta = meta
        self.root = Path(meta['root'])
        self.episodes, self.lowdim, self.lowdim_columns = load_lowdim(meta, lowdim_dir)
        if max_episodes:
            self.episodes = self.episodes.iloc[:max_episodes].reset_index(drop=True)
        self.ends = np.cumsum(self.episodes['length'].to_numpy())

    @property
    def frames(self):
        return int(self.ends[-1]) if len(self.ends) else 0

    def window_vectors(self, e, ep, start, stop):
        """Absolute state and action of episode ``e`` for frames [start, stop) plus per-frame
        validity, reading only the episode rows [start, stop] of the memory-mapped copy."""
        n = int(ep['length'])
        lo, hi = start, min(stop + 1, n)
        base = int(self.ends[e]) - n
        block = np.asarray(self.lowdim[base + lo:base + hi])

        def get(name, at):
            offset, width = self.lowdim_columns[name]
            return block[at - lo, offset:offset + width]
        return self._vectors(n, get, start, stop)

    def _vectors(self, n, get, start, stop):
        """``get(column, episode_rows) -> (len(rows), width)`` raw column values."""
        idx = np.arange(start, stop)
        width = 7 if self.rotvec else 10
        convert = pose_to_xyz_rotvec if self.rotvec else pose_to_xyz_rot6d
        state = np.zeros((len(idx), 2 * width), np.float64)
        action = np.zeros_like(state)
        present = np.zeros(2 * width, bool)
        use_next_state = self.meta['action_source'] == 'next_state'
        pose_source = 'state' if use_next_state else 'action'
        target = idx + 1 if use_next_state else idx
        valid = target < n
        clipped, target = np.minimum(idx, n - 1), np.minimum(target, n - 1)
        for arm in self.meta['arms']:
            o = ARMS.index(arm) * width
            gripper = o + width - 1
            present[o:o + width] = True
            pose = lambda kind, at: get(field(kind, arm, 'pose'), at)
            grip = lambda kind, at: get(field(kind, arm, 'gripper'), at).reshape(-1)
            state[:, o:gripper] = convert(pose('state', clipped), self.meta['state_layout'])
            state[:, gripper] = grip('state', clipped)
            action[:, o:gripper] = convert(pose(pose_source, target), self.meta['state_layout'])
            action[:, gripper] = grip('action', clipped)
        if not (np.isfinite(state).all() and np.isfinite(action).all()):
            raise ValueError('Non-finite EEF values')
        return state, action, valid, present

    def frame_images(self, ep, frame, read_video=None):
        images = []
        for view in VIEWS:
            cam = self.meta['cameras'][view]
            if cam is None:
                images.append(None)
                continue
            key = f'observation.images.{cam}'
            path = self.root / self.meta['video_path'].format(
                video_key=key, chunk_index=int(ep[f'videos/{key}/chunk_index']), file_index=int(ep[f'videos/{key}/file_index']))
            stamp = float(ep[f'videos/{key}/from_timestamp']) + frame / self.meta['fps']
            images.append(decode_frame(path, stamp) if read_video is None else read_video(path, stamp, view))
        return images

    def sample(self, rng, horizon, stats, opts, g=None):
        """One training sample. ``opts``: representation, training, color_jitter, image_input_mode,
        image_factor, image_max_pixels (see ``V00EEFMixture``)."""
        training = opts['training']
        if g is None:
            g = int(rng.integers(self.frames))
        e = bisect.bisect_right(self.ends, g)
        ep = self.episodes.iloc[e]
        frame = g - (int(self.ends[e - 1]) if e else 0)
        # Read both windows in one pass. Frame is local to the continuous, cleaned span.
        use_history_action = opts.get('use_history_action', False)
        count = min(frame, horizon) if use_history_action else 0
        state, action, valid, present = self.window_vectors(e, ep, frame - count, frame + horizon)
        if use_history_action:
            history_action = encode_past_actions(
                action[:count], state[count], self.meta['arms'], stats['action'], horizon, opts['representation']
            )
            state, action, valid = state[count:], action[count:], valid[count:]
        if not valid.any():
            return None  # last frame of a next-state dataset has no target
        if 'train_anchors' in self.meta and not valid.all():
            if not ep.get('natural_end', True):
                return None
            # Copy the whole final target, including the matching gripper for next_state.
            n = int(valid.sum())
            action[n:] = action[n - 1]
            valid[:] = True
        if opts['representation'] == 'state_rel_so3':
            action = abs_to_state_rel_so3(action, state[0], self.meta['arms'])
        mask = valid[:, None] & present[None]
        state = np.where(present, normalize(state[:1], stats['state']), 0).astype(np.float32)
        action = np.where(mask, normalize(action, stats['action']), 0).astype(np.float32)
        frame += int(ep.get('frame_offset', 0))  # original frame in the packed video
        frames = self.frame_images(ep, frame, opts.get('read_video'))
        if opts['image_input_mode'] == 'multi_view':
            # Natural aspect ratio per view; views the robot does not have are left out.
            kept = [(VIEW_LABELS[view], image) for view, image in zip(VIEWS, frames) if image is not None]
            labels = [opts['image_label_format'].format(index=i + 1, view=label) for i, (label, _) in enumerate(kept)]
            images = [Image.fromarray(image).convert('RGB') for _, image in kept]
            if not opts.get('qwen_native_resize', False):
                images = [resize_to_grid(image, opts['image_factor'], opts['image_max_pixels']) for image in images]
        else:
            labels, images = None, [compose_image(frames)]
        jitter = opts['color_jitter']
        if training and jitter:
            for enhance in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
                factor = rng.uniform(1 - jitter, 1 + jitter)  # same factor for every view of the sample
                images = [enhance(image).enhance(factor) for image in images]
        tasks = [t for t in np.atleast_1d(ep['tasks']).tolist() if str(t).strip().lower() not in INVALID_TASKS]
        lang = (tasks[int(rng.integers(len(tasks)))] if training else tasks[0]) if tasks else ''
        result = dict(image=images, state=state, action=action, action_mask=mask, lang=lang,
                      dataset_name=str(self.root), episode_index=int(ep['episode_index']), frame_index=frame)
        if use_history_action:
            result.update(history_action)
        if labels is not None:
            result['image_labels'] = labels
        return result


def write_atomic(path, text):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def plain_config(data_cfg):
    """A detached DictConfig, also unwrapping the trainer's AccessTrackedConfig."""
    from omegaconf import OmegaConf
    raw = getattr(data_cfg, '_cfg', data_cfg)
    return OmegaConf.create(OmegaConf.to_container(raw, resolve=True) if OmegaConf.is_config(raw) else raw)


def action_representation(cfg):
    """Keep the original action names in prepared indices and fingerprints."""
    if 'delta_action' not in cfg:
        return cfg.get('action_representation') or 'abs'
    delta = cfg['delta_action']
    if not isinstance(delta, bool):
        raise ValueError('delta_action must be true or false')
    mode = 'state_rel_so3' if delta else 'abs'
    if cfg.get('action_representation', mode) != mode:
        raise ValueError('Conflicting delta_action and action_representation')
    return mode


def _weighting_settings(cfg):
    """Opt in explicitly. Never reuse statistics for another sampling distribution."""
    if (cfg.get('stats_weighting') != 'training_anchors'
            or cfg.get('sampling') != 'weighted_without_replacement'
            or cfg.get('stats_quantile_method') != 'histogram'
            or not 1 <= int(cfg.get('action_horizon') or 0) <= 4096):
        raise ValueError('training_anchors requires weighted_without_replacement, histogram and a valid horizon')
    weights = [float(s.get('weight', 1)) for s in cfg.sources]
    if not weights or not all(0 < w < float('inf') for w in weights):
        raise ValueError('training_anchors requires positive finite source weights')
    manifest = cfg.get('invalid_video_ranges_file')
    digest = None
    if manifest:
        path = Path(__file__).resolve().parents[2] / manifest
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(method='training_anchors', version=2, video_sha256=digest)


def source_settings(data_cfg):
    """The data_cfg keys that determine the prepared index and statistics, as plain JSON."""
    from omegaconf import OmegaConf
    # Both modes use the same raw statistics, so switching modes does not invalidate the cache.
    if data_cfg.get('normalization', 'legacy') not in ('legacy', 'quantile'):
        raise ValueError("datasets.vla_data.normalization must be 'legacy' or 'quantile'")
    keys = ('sources', 'max_subsets_per_source', 'max_episodes_per_subset', 'stats_episodes_per_subset',
            'action_horizon', 'seed')
    settings = OmegaConf.to_container(OmegaConf.create({k: data_cfg.get(k) for k in keys}), resolve=True)
    settings['action_representation'] = action_representation(data_cfg)
    if settings['action_representation'] not in ACTION_REPRESENTATIONS:
        raise ValueError(f'action_representation must be one of {ACTION_REPRESENTATIONS}')
    method = data_cfg.get('stats_quantile_method')
    if settings['stats_episodes_per_subset'] == 'all' or method is not None:
        if settings['stats_episodes_per_subset'] != 'all' or method != 'histogram':
            raise ValueError('Use stats_episodes_per_subset: all with stats_quantile_method: histogram')
        # Leave the original fingerprint unchanged for sampled configurations.
        settings['stats_quantile_method'] = method
    if any(s.get('segments_dir') for s in settings['sources']):
        settings['segment_version'] = 1
    if data_cfg.get('stats_weighting') is not None:
        settings['stats_weighting'] = _weighting_settings(data_cfg)
    fraction = data_cfg.get('validation_fraction', 0)
    if fraction:
        if 'stats_weighting' not in settings or not 0 < fraction < 1:
            raise ValueError('Held-out validation requires training_anchors and a fraction in (0, 1)')
        settings['validation_fraction'] = float(fraction)
    rotation = data_cfg.get('rotation_representation', 'rot6d')
    if rotation == 'rotvector':
        settings['rotation_representation'] = rotation
    elif rotation != 'rot6d':
        raise ValueError(f'Unsupported rotation representation {rotation}')
    return settings


def eef_dim(settings):
    return ROTVEC_DIM if settings.get('rotation_representation') == 'rotvector' else DIM


def index_version(settings):
    return 'v00_eef14_rotvec_v1' if eef_dim(settings) == ROTVEC_DIM else INDEX_VERSION


def fingerprint(settings):
    # Only training-anchor statistics depend on the mixture weights.
    stable = json.loads(json.dumps(settings))
    if 'stats_weighting' not in stable:
        for source in stable['sources']:
            source.pop('weight', None)
    return hashlib.sha256((index_version(settings) + json.dumps(stable, sort_keys=True)).encode()).hexdigest()


def _action_targets(state, action, valid, arms, representation, horizon):
    """Every valid action target the sampler can emit for one episode."""
    if representation == 'abs':
        return action[valid]
    # Chunk step k of frame t is action[t + k] relative to state[t].
    n = len(state)
    return np.concatenate([abs_to_state_rel_so3(action[k:], state[:n - k], arms)[valid[k:]]
                           for k in range(min(horizon, n))])


def _subset_stats(meta, lowdim_dir, max_episodes, count, seed, representation, horizon, *, rotvec=False):
    """Frames, episodes and sampled statistics of one sub-dataset, read from its compact copy."""
    subset = Subset(meta, lowdim_dir, max_episodes, rotvec=rotvec)
    rng = np.random.default_rng([seed, int(hashlib.md5(meta['root'].encode()).hexdigest()[:8], 16)])
    chosen = rng.choice(len(subset.episodes), size=min(count, len(subset.episodes)), replace=False)
    moments, values = [], {'state': [], 'action': []}
    for e in sorted(chosen):
        ep = subset.episodes.iloc[e]
        state, action, valid, present = subset.window_vectors(e, ep, 0, int(ep['length']))
        targets = _action_targets(state, action, valid, meta['arms'], representation, horizon)
        for key, value in (('state', state), ('action', targets)):
            moments.append((key, present, value.min(0), value.max(0), value.sum(0), np.square(value).sum(0), len(value)))
            values[key].append(value)
    # A random subsample per sub-dataset; each kept row stands for frames / kept rows of the
    # sub-dataset, so the global quantiles weight sub-datasets by their frame counts.
    samples = {}
    for key, parts in values.items():
        value = np.concatenate(parts)
        keep = rng.choice(len(value), size=min(QUANTILE_ROWS_PER_SUBSET, len(value)), replace=False)
        samples[key] = (value[keep].astype(np.float32), subset.frames / len(keep), present)
    return subset.frames, len(subset.episodes), moments, samples


def _target_blocks(state, action, valid, arms, representation, horizon):
    """The same valid pairs as _action_targets, streamed in bounded blocks."""
    if representation == 'abs':
        yield action[valid]
        return
    if action.shape[-1] == ROTVEC_DIM:
        for k in range(min(horizon, len(state))):
            j = np.flatnonzero(valid[k:]) + k
            if len(j):
                yield abs_to_state_rel_so3(action[j], state[j - k], arms)
        return
    # Group by target j, paired with each reference t <= j < t + horizon.
    # This bounds temporary arrays even for very long demonstration episodes.
    offsets = np.arange(min(horizon, len(state)))
    width = max(1, 32768 // max(1, len(offsets)))
    rotations = {}
    for arm in arms:
        o = 0 if arm == 'left' else 10
        # Rot6d stores the first two columns of R_action @ R_state.T.
        # Compute just those rows of the transpose, already in flattening order.
        rotations[o] = (rot6d_to_matrix(state[:, o + 3:o + 9])[:, :2],
                        rot6d_to_matrix(action[:, o + 3:o + 9]).swapaxes(-1, -2))
    targets = np.flatnonzero(valid)
    for start in range(0, len(targets), width):
        rows = targets[start:start + width]
        i, k = np.nonzero(rows[:, None] >= offsets)
        j = rows[i]
        t = j - k
        out = action[j]
        for o, (reference, target_t) in rotations.items():
            out[:, o:o + 3] -= state[t, o:o + 3]
            out[:, o + 3:o + 9] = (reference[t] @ target_t[j]).reshape(-1, 6)
        yield out


def _full_subset_stats(meta, lowdim_dir, settings, first=0, stop=None):
    """Process a disjoint range of whole episodes with the original subset's weights."""
    if 'stats_weighting' in settings:
        from starVLA.dataloader.v00_histogram import training_anchor_stats
        return training_anchor_stats(meta, lowdim_dir, settings, first, stop)
    from starVLA.dataloader.v00_histogram import StreamingStats
    subset = Subset(meta, lowdim_dir, settings['max_episodes_per_subset'], rotvec=eef_dim(settings) == ROTVEC_DIM)
    horizon = int(settings['action_horizon'] or 32)
    if horizon < 1 or not subset.frames:
        raise ValueError(f'Invalid horizon or empty subset: {meta["root"]}')
    lengths = subset.episodes['length'].to_numpy(dtype=np.int64)
    if stop is None:
        stop = len(lengths)
    if not 0 <= first < stop <= len(lengths):
        raise ValueError(f'Invalid episode range [{first}, {stop}) for {meta["root"]}')
    # Each valid target j pairs with min(j+1, horizon) reference frames.
    # Normalize with the count across the WHOLE subset, even for short pieces.
    valid_rows = lengths - int(meta['action_source'] == 'next_state')
    if settings['action_representation'] == 'abs':
        action_rows = valid_rows
    else:
        h = np.minimum(valid_rows, horizon)
        action_rows = h * valid_rows - h * (h - 1) // 2
    for e in range(first, stop):
        length = lengths[e]
        state, action, valid, present = subset.window_vectors(e, {'length': length}, 0, int(length))
        if e == first:
            states, actions = StreamingStats(present), StreamingStats(present)
        states.update(state)
        for block in _target_blocks(state, action, valid, meta['arms'], settings['action_representation'], horizon):
            actions.update(block)
    if actions.count != int(action_rows[first:stop].sum()):
        raise RuntimeError('Action histogram count disagrees with the valid horizon target count')
    state_moment, state_bins = states.finish('state')
    if not actions.count:  # a shard of single-frame next-state segments
        return states.count, stop - first, [state_moment], dict(state=state_bins)
    action_moment, action_bins = actions.finish('action', subset.frames / int(action_rows.sum()))
    return states.count, stop - first, [state_moment, action_moment], dict(state=state_bins, action=action_bins)


def source_roots(settings):
    """Sub-dataset roots of every configured source, after exclusions and optional seeded subsampling."""
    seed = int(settings['seed'] or 42)
    result = []
    for i, source in enumerate(settings['sources']):
        roots = find_roots(source['path'])
        if excluded := source.get('exclude_subsets'):
            roots = [root for root in roots if str(root.relative_to(source['path'])) not in excluded]
        if settings['max_subsets_per_source']:
            rng = np.random.default_rng([seed, i])
            keep = sorted(rng.choice(len(roots), size=min(len(roots), settings['max_subsets_per_source']), replace=False))
            roots = [roots[j] for j in keep]
        if not roots:
            raise FileNotFoundError(f'No LeRobot dataset under {source["path"]}')
        result.append(roots)
    return result


def write_if_changed(path, text):
    if not (path.exists() and path.read_text() == text):
        write_atomic(path, text)


def plan(data_cfg, work_dir, workers=32):
    """Node 0: list every sub-dataset of the configured sources into ``work_dir/plan.json``."""
    data_cfg = plain_config(data_cfg)
    settings = source_settings(data_cfg)
    sources = []
    full = settings.get('stats_quantile_method') == 'histogram'
    expected_frames = []
    if 'stats_weighting' in settings:
        reader = VideoReader(data_cfg.get('invalid_video_ranges_file'))
        exclusions = {}
        for path, rule in reader.files.items():
            if reader.matches(path, rule):
                exclusions.setdefault(path.split('/videos/')[0], {})[path] = rule['ranges']
    work_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        for source, roots in zip(settings['sources'], source_roots(settings)):
            cameras = {**DEFAULT_CAMERAS, **(source.get('cameras') or {})}
            subsets = list(pool.map(lambda root: inspect_subset(root, cameras), roots))
            for meta in subsets:
                expected_frames.append(meta.pop('expected_frames'))
                meta['episode_source'] = source.get('episode_source') or 'meta'
                if 'stats_weighting' in settings:
                    meta['stats_weight'] = float(source.get('weight', 1.0))
                    meta['validation_key'] = [source['name'], str(Path(meta['root']).relative_to(source['path']))]
                    if meta['root'] in exclusions:
                        meta['stats_bad_ranges'] = exclusions[meta['root']]
            if source.get('segments_dir'):
                from starVLA.dataloader.v00_segments import prepare_segments
                prepare_segments(source, subsets, work_dir.resolve())
            sources.append(dict(name=source['name'], path=source['path'], subsets=subsets))
            print(f'[data] {source["name"]}: {len(subsets)} sub-datasets', flush=True)
    write_atomic(work_dir / 'plan.json', json.dumps(dict(
        fingerprint=fingerprint(settings), settings=settings, stats_key=data_cfg.get('stats_key', 'v00_eef'),
        normalization=data_cfg.get('normalization', 'legacy'),
        sources=sources, expected_frames=expected_frames if full else [])) + '\n')


def _build_subset(job):
    i, meta, cache, settings, threads = job
    try:
        data, arrays = lowdim_arrays(meta, threads)
        if 'segments' in meta:
            from starVLA.dataloader.v00_segments import compact
            data, arrays = compact(data, arrays, meta.pop('segments'), record_end='stats_weighting' in settings)
            if not len(data):
                return i, dict(meta=meta, error='No frames retained by cleaning')
        if 'stats_weighting' in settings:
            from starVLA.dataloader.v00_sampling import prepare_anchors
            prepare_anchors(meta, arrays, settings)
        changed = write_lowdim(meta, cache / LOWDIM_DIR, data, arrays)
        rows = len(data)
        if settings.get('stats_quantile_method') == 'histogram':
            lengths = arrays['length'][:settings['max_episodes_per_subset'] or None]
            if not len(lengths):
                raise ValueError('Empty episode table')
            return i, dict(meta=meta, frames=int(lengths.sum()), episodes=len(lengths), lengths=lengths,
                           moments=[], rows=rows, changed=changed)
        del data, arrays
        frames, episodes, moments, samples = _subset_stats(
            meta, cache / LOWDIM_DIR, settings['max_episodes_per_subset'], int(settings['stats_episodes_per_subset'] or 4),
            int(settings['seed'] or 42), settings['action_representation'], int(settings['action_horizon'] or 32),
            rotvec=eef_dim(settings) == ROTVEC_DIM)
    except Exception as exc:
        # An incomplete calculation must not silently remove a large dataset.
        if settings.get('stats_quantile_method') == 'histogram' and not isinstance(exc, VideoAlignmentError):
            raise RuntimeError(f'Could not prepare {meta["root"]}: {exc}') from exc
        return i, dict(meta=meta, error=f'{type(exc).__name__}: {exc}')
    return i, dict(meta=meta, frames=frames, episodes=episodes, moments=moments, samples=samples,
                   rows=rows, changed=changed)


def _limit_arrow_threads():
    """Parquet files are already read concurrently by lowdim_arrays."""
    import pyarrow as pa
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def _balanced_shard(expected, shard, num_shards):
    """Assign each subset exactly once, largest first, keeping its original index."""
    loads = [0] * num_shards
    mine = []
    for i in sorted(range(len(expected)), key=expected.__getitem__, reverse=True):
        owner = min(range(num_shards), key=loads.__getitem__)
        loads[owner] += max(1, expected[i])
        if owner == shard:
            mine.append(i)
    return mine


def _stats_pieces(results, target):
    """Split by cumulative frames, snapping each cut to the end of an episode."""
    pieces = []
    for i, result in results.items():
        if 'error' in result:
            continue
        ends = np.cumsum(result.pop('lengths'), dtype=np.int64)
        frames = int(ends[-1])
        count = (frames + target - 1) // target
        cuts = np.searchsorted(ends, frames * np.arange(1, count) // count) + 1
        first = 0
        for stop in [*cuts, len(ends)]:
            if stop > first:
                size = ends[stop - 1] - (ends[first - 1] if first else 0)
                pieces.append((int(size), i, first, int(stop)))
                first = int(stop)
    return sorted(pieces, reverse=True)


def _stats_piece(job):
    i, meta, lowdim_dir, settings, first, stop = job
    try:
        frames, _, moments, samples = _full_subset_stats(meta, lowdim_dir, settings, first, stop)
    except Exception as exc:
        raise RuntimeError(f'Could not compute {meta["root"]} episodes [{first}, {stop}): {exc}') from exc
    return i, frames, moments, samples


def build(data_root_dir, work_dir, shard=0, num_shards=1, workers=None, threads=4, extract_workers=None):
    """Extract this node's subsets once, then parallelize full statistics by episode range."""
    import multiprocessing
    plan = json.loads((work_dir / 'plan.json').read_text())
    cache = Path(data_root_dir)
    metas = [m for s in plan['sources'] for m in s['subsets']]
    mine = range(shard, len(metas), num_shards)
    full = plan['settings'].get('stats_quantile_method') == 'histogram'
    workers = workers or (10 if full else max(1, len(os.sched_getaffinity(0)) // threads))
    expected = plan.get('expected_frames')
    if full and expected:
        mine = _balanced_shard(expected, shard, num_shards)
    by_frame = full and expected and all(expected[i] > 0 for i in mine)
    total_work = sum(expected[i] for i in mine) if by_frame else len(mine)
    readers = workers
    if full:
        from starVLA.dataloader.v00_histogram import empty_histograms, merge_sparse
        readers = min(extract_workers or workers, max(1, len(mine)))
    print(f'[data] node {shard}/{num_shards}: regenerating {len(mine)} of {len(metas)} sub-datasets '
          f'into {cache} with {readers} processes', flush=True)
    results, start, changed, failed = {}, time.monotonic(), 0, 0
    completed, last = 0, start
    # multiprocessing.Pool rather than ProcessPoolExecutor: on Python 3.10, submitting thousands of
    # futures at once can deadlock the executor's wakeup pipe (fixed upstream in 3.12).
    ctx = multiprocessing.get_context('fork')
    with ctx.Pool(readers, initializer=_limit_arrow_threads if full else None) as pool:
        jobs = ((i, metas[i], cache, plan['settings'], threads) for i in mine)
        for done, (i, result) in enumerate(pool.imap_unordered(_build_subset, jobs), 1):
            results[i] = result
            changed += result.get('changed', False)
            failed += 'error' in result
            completed += expected[i] if by_frame else 1
            now = time.monotonic()
            if done % 100 == 0 or done == len(mine) or now - last >= 60:
                last = now
                elapsed = (now - start) / 60
                eta = elapsed * (total_work / completed - 1)
                print(f'[data] node {shard}: {done}/{len(mine)} done, {changed} rewritten, {failed} failed, '
                      f'{elapsed:.1f} min, {completed / total_work:.1%} by {"frames" if by_frame else "subsets"}, '
                      f'ETA {eta:.1f} min', flush=True)
    if full:
        # Finish extraction before forking the statistics workers so that the
        # large Arrow buffers are released and do not compete with histograms.
        histograms = empty_histograms(eef_dim(plan['settings']))
        frames = sum(r.get('frames', 0) for r in results.values())
        target = max(100_000, min(2_000_000, frames // (4 * workers)))
        pieces = _stats_pieces(results, target)
        if pieces:
            processes = min(workers, len(pieces))
            print(f'[stats] node {shard}: {len(pieces)} episode ranges, {frames:,} frames, '
                  f'{processes} processes', flush=True)
            completed, start = 0, time.monotonic()
            last = start
            jobs = ((i, metas[i], cache / LOWDIM_DIR, plan['settings'], first, stop)
                    for _, i, first, stop in pieces)
            if 'stats_weighting' in plan['settings']:
                from starVLA.dataloader.v00_histogram import window_kernel
                window_kernel()  # Compile once per preparation node before forking.
            with ctx.Pool(processes, initializer=_limit_arrow_threads) as pool:
                for i, size, moments, samples in pool.imap_unordered(_stats_piece, jobs):
                    merge_sparse(histograms, samples)
                    results[i]['moments'].extend(moments)
                    completed += size
                    now = time.monotonic()
                    if now - last >= 60 or completed == frames:
                        elapsed = (now - start) / 60
                        eta = elapsed * (frames / completed - 1)
                        print(f'[stats] node {shard}: {completed:,}/{frames:,} frames ({completed / frames:.1%}), '
                              f'{elapsed:.1f} min, ETA {eta:.1f} min', flush=True)
                        last = now
            if completed != frames:
                raise RuntimeError(f'Incomplete statistics on node {shard}: {completed}/{frames} frames')
        results['histograms'] = histograms
    tmp = work_dir / f'.node{shard}.{os.getpid()}.tmp'
    with tmp.open('wb') as stream:
        pickle.dump(results, stream, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, work_dir / f'node{shard}.pkl')


def finalize(data_root_dir, work_dir, num_shards=1):
    """Node 0: combine every node's results into ``index.json``, ``dataset_statistics.json`` and
    ``lowdim/COMPLETE``, and delete files of sub-datasets that are no longer in the version."""
    plan = json.loads((work_dir / 'plan.json').read_text())
    settings, cache = plan['settings'], Path(data_root_dir)
    dim = eef_dim(settings)
    results = {}
    full = settings.get('stats_quantile_method') == 'histogram'
    if full:
        from starVLA.dataloader.v00_histogram import empty_histograms, quantiles
        histograms = empty_histograms(dim)
    for shard in range(num_shards):
        # Written by this job's own nodes into its own run directory.
        with (work_dir / f'node{shard}.pkl').open('rb') as stream:
            node = pickle.load(stream)
        if full:
            for key, hist in node.pop('histograms').items():
                histograms[key] += hist
        results.update(node)
    metas = [m for s in plan['sources'] for m in s['subsets']]
    if set(results) != set(range(len(metas))):
        raise RuntimeError(f'{len(metas) - len(results)} sub-datasets have no build result')
    acc, pooled, skipped, kept = {}, {'state': [], 'action': []}, [], set()
    for i in range(len(metas)):
        result = results[i]
        meta = result['meta']
        if 'error' in result:
            # Sub-datasets whose data cannot be trusted (e.g. mp4 frames not aligned with episode
            # boundaries) are left out of the index and listed under index['skipped'].
            print(f'[data] skipping {meta["root"]}: {result["error"]}', flush=True)
            skipped.append(dict(root=meta['root'], error=result['error']))
            continue
        meta.update(frames=result['frames'], episodes=result['episodes'])
        kept.add(i)
        for key, sample in result.get('samples', {}).items():
            pooled[key].append(sample)
        for key, present, lo, hi, total, squares, n in result['moments']:
            a = acc.setdefault(key, dict(min=np.full(dim, np.inf), max=np.full(dim, -np.inf),
                                         sum=np.zeros(dim), sq=np.zeros(dim), n=np.zeros(dim)))
            a['min'][present] = np.minimum(a['min'], lo)[present]
            a['max'][present] = np.maximum(a['max'], hi)[present]
            weight = meta.get('stats_weight', 1.0)
            a['sum'][present] += total[present] * weight
            a['sq'][present] += squares[present] * weight
            a['n'][present] += n * weight
    if len(skipped) > 0.05 * len(metas):
        raise RuntimeError(f'{len(skipped)}/{len(metas)} sub-datasets failed; first: {skipped[0]}')
    sources, i = [], 0
    for source in plan['sources']:
        subsets = [results[j]['meta'] for j in range(i, i + len(source['subsets'])) if j in kept]
        i += len(source['subsets'])
        if not subsets:
            raise RuntimeError(f'Every sub-dataset of {source["name"]} failed')
        sources.append(dict(source, subsets=subsets, frames=sum(m['frames'] for m in subsets),
                            episodes=sum(m['episodes'] for m in subsets)))
        print(f'[data] {source["name"]}: {sources[-1]["episodes"]} episodes, {sources[-1]["frames"]} frames', flush=True)
    stats = {}
    for key, a in acc.items():
        if (a['n'] == 0).any():
            raise ValueError(f'No {key} statistics for some dimensions; no source covers both arms?')
        mean = a['sum'] / a['n']
        stat = dict(min=a['min'], max=a['max'], mean=mean, std=np.sqrt(np.maximum(a['sq'] / a['n'] - mean**2, 0)),
                    q01=np.zeros(dim), q99=np.zeros(dim))
        if full:
            if 'stats_weighting' in settings and not np.allclose(
                    histograms[key].sum(axis=1), a['n'], rtol=1e-8, atol=1e-8):
                raise ValueError(f'Inconsistent histogram and moment weights for {key}')
            stat['q01'], stat['q99'] = quantiles(histograms[key], a['min'], a['max'])
        else:
            for d in range(dim):  # only sub-datasets that have this arm
                rows = [(v[:, d], np.full(len(v), w)) for v, w, present in pooled[key] if present[d]]
                column, weight = np.concatenate([r[0] for r in rows])[:, None], np.concatenate([r[1] for r in rows])
                stat['q01'][d], stat['q99'][d] = weighted_quantiles(column, weight, [0.01, 0.99])[:, 0]
        stats[key] = {name: value.tolist() for name, value in stat.items()}
    apply_normalization(stats, settings['action_representation'], plan.get('normalization', 'legacy'))
    total = sum(s['frames'] for s in sources)
    index = dict(version=index_version(settings), fingerprint=plan['fingerprint'], settings=settings, stats_key=plan['stats_key'],
                 action_representation=settings['action_representation'], total_frames=total, sources=sources,
                 skipped=skipped)
    if 'stats_weighting' in settings:
        subsets = [m for source in sources for m in source['subsets']]
        index['train_anchors'] = sum(m['train_anchors'] for m in subsets)
        index['validation_episode_count'] = sum(len(m['validation_episodes']) for m in subsets)
        index['validation_frames'] = sum(hi - lo for m in subsets for _, lo, hi, _ in m['validation_ranges'])
        if settings.get('validation_fraction') and not index['validation_frames']:
            raise ValueError('No valid held-out action chunks')
    # Files of sub-datasets that left the version (or failed) and leftovers of killed writers.
    lowdim_dir = cache / LOWDIM_DIR
    keep = {p.name for m in (results[j]['meta'] for j in kept) for p in lowdim_paths(m, lowdim_dir)}
    for path in lowdim_dir.iterdir():
        if path.name not in keep and path.name != 'COMPLETE':
            path.unlink()
    write_if_changed(cache / 'dataset_statistics.json', json.dumps(
        {plan['stats_key']: dict(**stats, num_trajectories=sum(s['episodes'] for s in sources), num_transitions=total)},
        indent=2) + '\n')
    write_if_changed(cache / 'index.json', json.dumps(index, indent=1) + '\n')
    size = sum(p.stat().st_size for m in (results[j]['meta'] for j in kept) for p in lowdim_paths(m, lowdim_dir))
    frames = sum(results[j]['rows'] for j in kept)
    write_if_changed(lowdim_dir / 'COMPLETE', json.dumps(dict(fingerprint=plan['fingerprint'], frames=frames, bytes=size)) + '\n')
    changed = sum(results[j].get('changed', False) for j in kept)
    print(f'[data] {cache}: {len(kept)} sub-datasets ({changed} rewritten), {len(skipped)} skipped, '
          f'{frames} frames, {size / 1e9:.1f} GB', flush=True)
    return histograms if full else None


class V00EEFMixture(Dataset):
    def __init__(self, data_cfg, training=True):
        sampling = data_cfg.get('sampling', 'weighted')
        normalization = data_cfg.get('normalization', 'legacy')
        self.rotvec = eef_dim(data_cfg) == ROTVEC_DIM
        stats_key = data_cfg.get('stats_key')
        representation = action_representation(data_cfg)
        use_history_action = data_cfg.get('delta_flow_noise_std') is not None
        data_cfg = plain_config(data_cfg)
        root = Path(data_cfg.data_root_dir)
        self.index = json.loads((root / 'index.json').read_text())
        if self.index['fingerprint'] != fingerprint(source_settings(data_cfg)):
            raise ValueError(f'{root} was prepared for other sources/settings; rebuild the normalization cache')
        if ((stats_key is not None and self.index['stats_key'] != stats_key)
                or self.index['action_representation'] != representation):
            raise ValueError(f'{root} does not match the requested statistics and action representation')
        self.stats_all = json.loads((root / 'dataset_statistics.json').read_text())
        self.stats = self.stats_all[self.index['stats_key']]
        # A previous run may have prepared the same cache with different normalization bounds.
        apply_normalization(self.stats, self.index['action_representation'], normalization)
        self.horizon = int(data_cfg.get('action_horizon', 32))
        self.seed = int(data_cfg.get('seed', 42))
        # image_input_mode: composite = one 320x384 canvas; multi_view = one natural-aspect image
        # per available view. Qwen can own resizing so it sees the original RGB pixels.
        self.opts = dict(representation=self.index['action_representation'], training=training,
                         use_history_action=use_history_action,
                         color_jitter=float(data_cfg.get('color_jitter', 0.0)),
                         image_input_mode=str(data_cfg.get('image_input_mode', 'composite')),
                         qwen_native_resize=data_cfg.get('qwen_native_resize', False),
                         image_factor=int(data_cfg.get('image_factor', 28)),
                         image_max_pixels=int(data_cfg.get('image_max_pixels', 50176)),
                         image_label_format=str(data_cfg.get('image_label_format', DEFAULT_IMAGE_LABEL_FORMAT)))
        if self.opts['image_input_mode'] not in IMAGE_INPUT_MODES:
            raise ValueError(f'image_input_mode must be one of {IMAGE_INPUT_MODES}')
        self.max_episodes = data_cfg.get('max_episodes_per_subset')
        weights = {s['name']: float(s.get('weight', 1.0)) for s in data_cfg.sources}
        self.sources = self.index['sources']
        mass = np.array([weights[s['name']] * s['frames'] for s in self.sources], dtype=np.float64)
        if not np.isfinite(mass).all() or (mass < 0).any() or mass.sum() <= 0:
            raise ValueError('Source weights must be non-negative with a positive total')
        self.source_p = mass / mass.sum()
        self.subset_p = [np.array([m['frames'] for m in s['subsets']], np.float64) / s['frames'] for s in self.sources]
        self.length = int(data_cfg.get('samples_per_epoch') or self.index['total_frames'])
        self.loaded = OrderedDict()
        self.video_reader = VideoReader(data_cfg.get('invalid_video_ranges_file'))
        self.failures = 0
        self.lowdim_dir = root / LOWDIM_DIR
        marker = self.lowdim_dir / 'COMPLETE'
        if not marker.exists() or json.loads(marker.read_text()).get('fingerprint') != self.index['fingerprint']:
            raise ValueError(f'{marker} is missing or belongs to another index; rebuild the normalization cache')

        self.frame_order = None
        if sampling not in ('weighted', 'weighted_without_replacement'):
            raise ValueError(f'Unsupported sampling mode: {sampling}')
        if training and sampling == 'weighted_without_replacement':
            from .v00_sampling import WeightedFrameOrder
            import torch.distributed as dist

            world = dist.get_world_size() if dist.is_initialized() else 1
            batch = data_cfg.get('global_batch_size') or data_cfg.per_device_batch_size * world
            self.frame_order = WeightedFrameOrder(self, weights, batch)
            if 'train_anchors' in self.index:
                self.source_p = np.asarray(self.frame_order.mass, dtype=np.float64) / self.frame_order.total
            # Avoid Accelerate padding the last batch by replaying the first indices.
            self.length = self.frame_order.length

    def set_epoch(self, epoch):
        if self.frame_order is not None:
            self.frame_order.epoch.fill_(epoch)

    def __len__(self):
        return self.length

    def save_dataset_statistics(self, path):
        Path(path).write_text(json.dumps(self.stats_all, indent=2) + '\n')

    def subset(self, si, ji):
        key = (si, ji)
        if key not in self.loaded:
            self.loaded[key] = Subset(self.sources[si]['subsets'][ji], self.lowdim_dir, self.max_episodes,
                                      rotvec=self.rotvec)
            if len(self.loaded) > 256:
                self.loaded.popitem(last=False)
        self.loaded.move_to_end(key)
        return self.loaded[key]

    def validation_sample(self, si, ji, span, offset):
        # The range stores both original video frames and compact lowdim row numbers.
        episode, start, stop, base = span
        frame = start + offset
        if not start <= frame < stop:
            raise IndexError('Invalid held-out frame offset')
        source = self.sources[si]
        read_video = partial(self.video_reader.read, source=source['name'], index=frame, attempt=1)
        opts = dict(self.opts, training=False, read_video=read_video)
        sample = self.subset(si, ji).sample(None, self.horizon, self.stats, opts, base + offset)
        if sample is None or (sample['episode_index'], sample['frame_index']) != (episode, frame):
            raise ValueError('Validation index does not match the cached episode')
        sample['source'] = source['name']
        sample['validation_weight'] = source['subsets'][ji]['stats_weight']
        return sample

    def __getitem__(self, index):
        index = int(index)
        order = self.frame_order
        if order is not None:
            index += order.start + int(order.epoch) * self.length
            si, ji, g = order.location(index)
        rng = np.random.default_rng([self.seed, index])
        error = None
        weighted = 'train_anchors' in self.index
        if weighted and order is None:
            raise ValueError('Read held-out samples through the PIM validation loader')
        for attempt in range(1, 21):
            # Retry once, then replace only from the same source's allowed training starts.
            if weighted and attempt > 2:
                si, ji, g = order.source_location(si, int(rng.integers(len(order.orders[si]))))
            elif order is None or attempt > 2:
                si = int(rng.choice(len(self.sources), p=self.source_p))
                ji = int(rng.choice(len(self.subset_p[si]), p=self.subset_p[si]))
                g = None
            source = self.sources[si]['name']
            read_video = partial(self.video_reader.read, source=source, index=index, attempt=attempt)
            try:
                subset = self.subset(si, ji)
                options = dict(self.opts, read_video=read_video)
                sample = subset.sample(rng, self.horizon, self.stats, options, g)
            except Exception as exc:  # corrupt frame/video: resample, but never silently forever
                error = exc
                self.failures += 1
                if not isinstance(exc, VideoSampleError):
                    logger.warning('V00 sample failed source=%s path=%s rank=%s index=%s attempt=%d/20 count=%d detail=%r',
                                   source, self.sources[si]['subsets'][ji]['root'], os.environ.get('RANK', 'standalone'),
                                   index, attempt, self.failures, exc)
                continue
            if sample is not None:
                sample['source'] = source
                return sample
        raise RuntimeError(f'Could not draw a valid sample for index {index}') from error


def get_vla_dataset(data_cfg, training=True, **kwargs):
    return V00EEFMixture(data_cfg, training=training)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('plan', 'build', 'finalize'))
    parser.add_argument('--config-yaml', required=True)
    parser.add_argument('--data-root-dir', required=True, help='Data version directory, e.g. playground/Datasets/lowdim/<version>')
    parser.add_argument('--work-dir', required=True, help='Scratch directory of this launch, shared by all nodes')
    parser.add_argument('--workers', type=int, default=None, help='build: processes (default: CPUs / threads)')
    parser.add_argument('--threads', type=int, default=4, help='build: parquet shards read in parallel per process')
    parser.add_argument('--shard', type=int, default=0, help='build: this node handles index %% num_shards == shard')
    parser.add_argument('--num-shards', type=int, default=1)
    args = parser.parse_args()
    work_dir = Path(args.work_dir)
    if args.command == 'plan':
        from omegaconf import OmegaConf
        return plan(OmegaConf.load(args.config_yaml).datasets.vla_data, work_dir)
    if args.command == 'build':
        return build(args.data_root_dir, work_dir, args.shard, args.num_shards, args.workers, args.threads)
    return finalize(args.data_root_dir, work_dir, args.num_shards)


if __name__ == '__main__':
    main()
