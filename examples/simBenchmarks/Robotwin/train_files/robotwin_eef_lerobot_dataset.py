"""Read EEF20 LeRobot v3 and attach optional source-aligned grounding labels."""
import bisect
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import fcntl
import hashlib
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryFile

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

from examples.simBenchmarks.Robotwin.robotwin_eef import pim_ode_start, EPS, ROTATION_DIMS, compose_image, image_frame_indices, normalize
from examples.simBenchmarks.Robotwin.train_files.robotwin_eef_dataset import write_json
from starVLA.dataloader import v00_eef_lerobot as pim
from starVLA.dataloader.pim_cot import ROBOTWIN_BBOX_MOTION_FRAME, ROBOTWIN_BOX_PROMPT
from examples.simBenchmarks.Robotwin.train_files.pim_bbox_motion import collect_boxes, motion_answer

CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
DEFAULT_DATASET = Path('/share/project/robot-rfm/robot-processed-data/lerobot_v3_data/robotwin2.0_EEF20_Lerobotv3')
DEFAULT_COT = Path('/share/project/robot-rfm/robot-processed-data/lerobot_v3_data/robotwin2.0_Lerobotv3_cot/clean/20261029_v1')
COT_PROFILES = ('groundingpi_target_only', 'groundingpi_extended', 'pim_bbox_motion')
MULTIVIEW_FRAME = 'head_xyxy_999_world_tcp_v1'


def cot_frame(mode):
    return {'multi_view': MULTIVIEW_FRAME, 'composite': 'composite_320x384_v1',
            'separate': 'head_camera_320x240_v1'}[mode]


COMPOSITE_COT_PROMPT = (
    'The image is a three-view composite: the head view occupies the full width of the top two thirds; '
    'the left and right wrist views are at the bottom. Locate only the current or next directly '
    'manipulated objects or parts in the TOP HEAD VIEW for this task, including held objects. '
    'Return GroundingPI bbox entries only, without arm labels, using xyxy coordinates on the '
    '0-999 grid of the ENTIRE composite image, not the head view alone.'
)

SEPARATE_COT_PROMPT = (
    'Three images are provided in order: head camera, left wrist camera, right wrist camera. '
    'Locate only the current or next directly manipulated objects or parts in the FIRST (head camera) '
    'image for this task, including held objects. Return GroundingPI bbox entries only, without arm '
    'labels, using xyxy coordinates on the 0-999 grid of the FIRST image.'
)

EXTENDED_COMPOSITE_COT_PROMPT = (
    'The image is a three-view composite: the head view occupies the full width of the top two thirds; '
    'the left and right wrist views are at the bottom. Return bbox.objects, bbox.interaction_target, '
    'point.interaction_points and point.trajectory, using GroundingPI object references and coordinate tokens. '
    'All bounding boxes refer to the current TOP HEAD VIEW and use xyxy coordinates on the 0-999 grid '
    'of the ENTIRE composite image. L and R identify the robot physical left and right arms. '
    'Interaction targets are current or next directly manipulated objects, including held objects. '
    'Interaction points and trajectories are 3D gripper TCP positions in WORLD XYZ, NOT image coordinates: '
    'X/Y in [-1,1] meters and Z in [0,2] meters, each axis quantized to 0-999. '
    'Trajectory tuples are in time order; the strictly future next known interaction point is also '
    'the trajectory endpoint. These 3D tuples are a project extension of GroundingPI. '
    'An object reference without a box has unknown image location; unknown is not a negative label.'
)


def map_cot_to_composite(answer):
    """Map native head-image bbox tokens into the top 256 rows of a 384-row canvas."""
    entry = re.compile(r'<\|object_ref_start\|>[^<>]+<\|object_ref_end\|>'
                       r'<\|box_start\|>((?:<\d+>){4}(?:\s*,\s*(?:<\d+>){4})*)<\|box_end\|>')
    coordinates = re.compile(r'<(\d+)><(\d+)><(\d+)><(\d+)>')

    def convert(match):
        x1, y1, x2, y2 = map(int, match.groups())
        if not (0 <= x1 <= x2 <= 999 and 0 <= y1 <= y2 <= 999):
            raise ValueError('Invalid target-only CoT bbox coordinates')
        return f'<{x1}><{(2*y1+1)//3}><{x2}><{(2*y2+1)//3}>'

    cursor, pieces = 0, []
    for match in entry.finditer(answer):
        separator = answer[cursor:match.start()].strip()
        if separator and (cursor == 0 or separator != ','):
            raise ValueError('Invalid target-only CoT bbox syntax')
        start = match.group(0).split('<|box_start|>')[0]
        pieces.append(answer[cursor:match.start()] + start + '<|box_start|>' +
                      coordinates.sub(convert, match.group(1)) + '<|box_end|>')
        cursor = match.end()
    if not pieces or answer[cursor:].strip():
        raise ValueError('Invalid target-only CoT bbox syntax')
    return ''.join(pieces) + answer[cursor:]


def map_extended_cot_to_composite(answer):
    """Transform only bbox sections; world-coordinate tokens must remain unchanged."""
    headers = ('bbox.objects:', 'bbox.interaction_target:', 'point.interaction_points:', 'point.trajectory:')
    entry = re.compile(r'<\|object_ref_start\|>([^<>]+)<\|object_ref_end\|>'
                       r'(?:<\|box_start\|>([^\n]*?)<\|box_end\|>)?')
    section, arms, populated, result = -1, set(), False, []
    for line in answer.splitlines(keepends=True):
        text = line.strip()
        if text in headers:
            if headers.index(text) != section + 1 or (section >= 0 and not populated):
                raise ValueError('Invalid extended CoT section order or empty section')
            if section >= 1 and arms != {'L', 'R'}:
                raise ValueError('Extended CoT requires both physical arms')
            section += 1
            arms, populated = set(), False
            result.append(line)
            continue
        if section < 0 or not text:
            raise ValueError('Invalid extended CoT section body')
        if section >= 1:
            if text[:2] not in ('L:', 'R:') or text[0] in arms:
                raise ValueError('Invalid extended CoT arm label')
            arms.add(text[0])
            text = text[2:]
        if text == 'unknown':
            result.append(line)
            populated = True
            continue
        cursor, converted = 0, []
        for match in entry.finditer(text):
            if text[cursor:match.start()].strip() not in ('', ','):
                raise ValueError('Invalid extended CoT entry separator')
            payload = match.group(2)
            replacement = match.group(0)
            if section < 2:
                if payload is not None:
                    replacement = map_cot_to_composite(replacement)
            else:
                label = 'interaction point' if section == 2 else 'trajectory'
                if match.group(1) != label or payload is None or not re.fullmatch(r'<\d+><\d+><\d+>(?:,<\d+><\d+><\d+>)*', payload):
                    raise ValueError('Invalid extended CoT world XYZ tuples')
                values = [int(v) for v in re.findall(r'<(\d+)>', payload)]
                if max(values) > 999 or len(values) > (3 if section == 2 else 15):
                    raise ValueError('Extended CoT XYZ coordinates or trajectory length out of range')
            converted.append(text[cursor:match.start()] + replacement)
            cursor = match.end()
        if not converted or text[cursor:].strip():
            raise ValueError('Invalid extended CoT entry syntax')
        # Preserve point/trajectory sections byte-for-byte, including their formatting.
        result.append(line if section >= 2 else line.replace(text, ''.join(converted) + text[cursor:], 1))
        populated = True
    if section != 3 or not populated or arms != {'L', 'R'}:
        raise ValueError('Incomplete extended CoT answer')
    return ''.join(result)


def episode_metadata(root):
    rows = pd.concat([pd.read_parquet(p) for p in sorted((root / 'meta/episodes').rglob('*.parquet'))])
    if rows.episode_index.duplicated().any():
        raise ValueError(f'Duplicate episode IDs: {root}')
    return {int(row['episode_index']): row for row in rows.to_dict('records')}


def sample_count(source):
    """New RGB tables already omit the terminal observation; legacy tables retain it."""
    length = int(source['length'])
    if 'raw_length' in source:
        if int(source['raw_length']) != length + 1:
            raise ValueError('Invalid raw_length for next-frame EEF transitions')
        count = length
    else:
        count = length - 1
    if count < 1:
        raise ValueError('EEF episode has no action transitions')
    return count


class ShardCache:
    """Bound memory independently of the number of visited episodes."""
    def __init__(self, columns=None):
        self.columns = columns
        self.tables = OrderedDict()

    def read(self, path):
        if path not in self.tables:
            table = pd.read_parquet(path, columns=self.columns)
            self.tables[path] = (table, table.groupby('episode_index', sort=False).indices)
            if len(self.tables) > 2:
                self.tables.popitem(last=False)
        self.tables.move_to_end(path)
        return self.tables[path]

    def episode(self, path, episode_id):
        table, groups = self.read(path)
        return table.iloc[groups[episode_id]]


class CoTAnnotations:
    def __init__(self, root, sources, image_input_mode='composite', profile='groundingpi_target_only'):
        if image_input_mode not in ('composite', 'separate', 'multi_view'):
            raise ValueError(f'Unsupported image_input_mode: {image_input_mode}')
        self.image_input_mode = image_input_mode
        if profile not in COT_PROFILES or (profile == 'groundingpi_extended' and image_input_mode == 'separate'):
            raise ValueError('Extended CoT requires composite or multi_view images')
        if image_input_mode == 'multi_view' and profile == 'groundingpi_target_only':
            raise ValueError('Multi-view CoT requires groundingpi_extended or pim_bbox_motion')
        if profile == 'pim_bbox_motion' and image_input_mode != 'multi_view':
            raise ValueError('PIM boxes and motion require multi_view')
        self.profile = profile
        self.root = Path(root).resolve()
        source_profile = 'general' if profile == 'pim_bbox_motion' else profile
        self.dataset = self.root / 'datasets' / source_profile
        self.info = json.loads((self.dataset / 'meta/info.json').read_text())
        contract = json.loads((self.dataset / 'meta/cot_contract.json').read_text())
        if contract['profile'] != source_profile or contract['bbox_camera'] != 'observation.images.cam_high':
            raise ValueError('Expected matching CoT profile on the current head camera')
        if profile == 'pim_bbox_motion':
            self.aux_prompt = ROBOTWIN_BOX_PROMPT
            entities = json.loads((self.root / 'shared/annotations/entity_catalog.json').read_text())
            self.catalog = {e['episode_index']: {obj['name']: obj['label'] for obj in e['entities']} for e in entities}
        elif image_input_mode == 'multi_view':
            setup = (self.dataset / 'meta/model_visible_setup.txt').read_text().strip()
            self.aux_prompt = f"Boxes refer to Picture 1 (Head View). {setup}\n{contract['request']}\n"
        mapping = pd.read_parquet(self.root / 'shared/annotations/episode_mapping.parquet')
        self.episodes = episode_metadata(self.dataset)
        lookup = {}
        for row in mapping.to_dict('records'):
            key = (row['source_task'], int(row['source_episode']))
            if key in lookup:
                raise ValueError(f'Duplicate CoT source: {key}')
            lookup[key] = row
        self.mapping = {}
        for source in sources:
            key = (source['source_task'], int(source['local_episode_index']))
            row = lookup.get(key)
            if row is None or int(row['frames']) != sample_count(source):
                raise ValueError(f'CoT source/length mismatch: {key}')
            episode = self.episodes[int(row['episode_index'])]
            if int(episode['length']) != int(row['frames']):
                raise ValueError(f'CoT metadata length mismatch: {key}')
            self.mapping[int(source['episode_index'])] = int(row['episode_index'])
        if len(set(self.mapping.values())) != len(sources):
            raise ValueError('CoT mapping must be one-to-one')
        self.annotation_root = self.dataset / 'annotations'
        if not self.annotation_root.is_dir():
            self.annotation_root = self.root / 'shared/annotations'
        self.answers = ShardCache(['episode_index', 'frame_index', 'index', 'annotation.cot', 'annotation.cot_available'])
        self.qc_column = 'minimal_format_metadata_json' if profile == 'groundingpi_extended' else 'target_only_metadata_json'
        self.qc = ShardCache(['episode_index', 'frame_index', 'index', 'metadata_json', self.qc_column])

    def sample(self, episode_id, frame):
        if self.profile == 'pim_bbox_motion':
            raise ValueError('PIM motion requires the prepared EEF action window')
        cot_id = self.mapping[episode_id]
        meta = self.episodes[cot_id]
        relative = self.info['data_path'].format(chunk_index=int(meta['data/chunk_index']), file_index=int(meta['data/file_index']))
        row = self.answers.episode(self.dataset / relative, cot_id).iloc[frame]
        qc = self.qc.episode(self.annotation_root / relative, cot_id).iloc[frame]
        identity = (cot_id, frame, int(meta['dataset_from_index']) + frame)
        for value in (row, qc):
            if tuple(int(value[k]) for k in ('episode_index', 'frame_index', 'index')) != identity:
                raise ValueError('CoT frame identity mismatch')
        metadata = json.loads(qc['metadata_json'])
        answer = row['annotation.cot']
        available = bool(row['annotation.cot_available']) and isinstance(answer, str) and bool(answer.strip())
        coordinate_frame = cot_frame(self.image_input_mode)
        if available and self.image_input_mode == 'composite':
            answer = (map_extended_cot_to_composite if self.profile == 'groundingpi_extended' else map_cot_to_composite)(answer)
        qc_metadata = json.loads(qc[self.qc_column])
        if self.profile == 'groundingpi_extended':
            qc_metadata = dict(metadata, **qc_metadata, answer_available=available)
        return dict(cot=answer if available else None,
                    cot_coordinate_frame=coordinate_frame, lang=metadata['cot_primary_instruction'],
                    cot_metadata=qc_metadata, cot_episode_index=cot_id)


    def validate(self, cache=None):
        motion = self.profile == 'pim_bbox_motion'
        self.bbox_stats = dict(box_frames=0, boxes=0, needs_review=0)
        identities = ShardCache(['episode_index', 'frame_index', 'index'] + (['metadata_json'] if motion else []))
        eligible = 0
        # Cache only the original answer strings, in EEF sample order. Shuffling otherwise
        # decodes several large Parquet and QC shards for every training batch.
        answers = []
        for eid in sorted(self.mapping):
            cot_id = self.mapping[eid]
            ep = self.episodes[cot_id]
            relative = self.info['data_path'].format(chunk_index=int(ep['data/chunk_index']), file_index=int(ep['data/file_index']))
            rows = self.answers.episode(self.dataset / relative, cot_id)
            qc = identities.episode(self.annotation_root / relative, cot_id)
            for table in (rows, qc):
                np.testing.assert_array_equal(table.frame_index, np.arange(int(ep['length'])))
                np.testing.assert_array_equal(table['index'], np.arange(int(ep['dataset_from_index']), int(ep['dataset_from_index']) + int(ep['length'])))
            valid = rows['annotation.cot_available'] & rows['annotation.cot'].fillna('').str.strip().ne('')
            if motion:
                if not valid.all():
                    raise ValueError('Incomplete RoboTwin general annotation table')
                answers.extend(collect_boxes(rows, qc, self.catalog[cot_id], self.bbox_stats))
                eligible += len(rows)  # Every transition also gets an online motion label.
                continue
            for answer in rows.loc[valid, 'annotation.cot'].unique():
                (map_extended_cot_to_composite if self.profile == 'groundingpi_extended' else map_cot_to_composite)(answer)
            eligible += int(valid.sum())
            if self.image_input_mode == 'multi_view':
                if not valid.all():
                    raise ValueError('Full RoboTwin extended CoT requires an answer for every transition')
                answers.extend(rows['annotation.cot'])
        if answers:
            import pyarrow as pa
            table = pa.table({'cot': answers})
            with pa.ipc.new_file(str(cache / 'cot.arrow'), table.schema) as writer:
                writer.write_table(table)
        return eligible


def source_fingerprint(root, cot_root, image_input_mode='composite', instruction_paths=(), cot_profile='groundingpi_target_only'):
    paths = [root / 'source_episodes.jsonl', *sorted((root / 'meta').rglob('*')),
             *sorted((root / 'data').rglob('*.parquet')), *sorted((root / 'videos').rglob('*.mp4'))]
    if cot_root is not None:
        paths += sorted(Path(cot_root).rglob('*.parquet'))
        source_profile = 'general' if cot_profile == 'pim_bbox_motion' else cot_profile
        meta = Path(cot_root) / 'datasets' / source_profile / 'meta'
        paths += sorted(meta.glob('*.json'))
        paths += [meta / 'model_visible_setup.txt']
        if cot_profile == 'pim_bbox_motion':
            paths.append(Path(cot_root) / 'shared/annotations/entity_catalog.json')
    digest = hashlib.sha256()
    if cot_profile != 'groundingpi_target_only':
        digest.update(cot_profile.encode())
        if image_input_mode == 'composite':
            digest.update(EXTENDED_COMPOSITE_COT_PROMPT.encode())
    if instruction_paths:
        digest.update(b'instruction_source=seen100_v1')
        with ThreadPoolExecutor(max_workers=16) as pool:
            for path, content in zip(instruction_paths, pool.map(Path.read_bytes, instruction_paths)):
                digest.update(str(path).encode())
                digest.update(content)
    if cot_root is not None:
        frame = ROBOTWIN_BBOX_MOTION_FRAME if cot_profile == 'pim_bbox_motion' else cot_frame(image_input_mode)
        digest.update(frame.encode())
    for path in paths:
        if path.is_file():
            stat = path.stat()
            digest.update(f'{path}:{stat.st_size}:{stat.st_mtime_ns}\n'.encode())
    return digest.hexdigest()


def _index_split(root, sources, instruction_source, rows, moments, vectors, relative_file):
    info = json.loads((root / 'meta/info.json').read_text())
    if info['codebase_version'] != 'v3.0' or info['fps'] != 50:
        raise ValueError('Expected EEF LeRobot v3 at 50 FPS')
    expected_names = [f'{arm}_{name}' for arm in ('left', 'right') for name in
                      ('x', 'y', 'z', 'r00', 'r10', 'r20', 'r01', 'r11', 'r21', 'gripper')]
    for key in ('observation.state', 'action'):
        feature = info['features'][key]
        if feature['shape'] != [20] or feature.get('names') not in (expected_names, [expected_names]):
            raise ValueError(f'Expected left/right EEF20 column order: {key}')
    metadata = episode_metadata(root)
    if len(sources) != info['total_episodes'] or set(metadata) != {int(s['episode_index']) for s in sources}:
        raise ValueError('EEF source/metadata episodes differ')
    tables = ShardCache()
    first_episode = len(rows)
    for source in sorted(sources, key=lambda s: s['episode_index']):
        eid, n = int(source['episode_index']), int(source['length'])
        samples = sample_count(source)
        ep = metadata[eid]
        path = root / info['data_path'].format(chunk_index=int(ep['data/chunk_index']), file_index=int(ep['data/file_index']))
        frame = tables.episode(path, eid)
        if len(frame) != n or int(ep['length']) != n:
            raise ValueError(f'EEF episode length mismatch: {eid}')
        np.testing.assert_array_equal(frame.frame_index, np.arange(n))
        np.testing.assert_array_equal(frame['index'], np.arange(int(ep['dataset_from_index']), int(ep['dataset_to_index'])))
        np.testing.assert_allclose(frame.timestamp, np.arange(n) / 50, atol=1e-5)
        values = {}
        for key, column in (('state', 'observation.state'), ('action', 'action')):
            value = np.stack(frame[column]).astype(np.float64)
            if value.shape != (n, 20) or not np.isfinite(value).all():
                raise ValueError(f'Invalid {column}: episode {eid}')
            values[key] = value
        np.testing.assert_allclose(values['action'][:-1], values['state'][1:], atol=1e-6)
        if samples < n:
            np.testing.assert_allclose(values['action'][-1], values['state'][-1], atol=1e-6)
        for key, value in values.items():
            if relative_file is not None:
                value = value[:samples]
                if key == 'action':
                    value = pim.action_targets(values['state'][:samples], value, np.ones(samples, dtype=bool),
                                               pim.ARMS, 'state_rel_so3', 32)
                    value.astype(np.float32).tofile(relative_file)
            moments[key].append((len(value), value.min(0), value.max(0), value.sum(0), np.square(value).sum(0)))
        videos = {}
        for cam in CAMERAS:
            key = 'observation.images.' + cam
            prefix = 'videos/' + key
            video = root / info['video_path'].format(video_key=key, chunk_index=int(ep[prefix+'/chunk_index']), file_index=int(ep[prefix+'/file_index']))
            if not video.is_file():
                raise FileNotFoundError(video)
            videos[cam] = dict(path=str(video), start=float(ep[prefix+'/from_timestamp']))
        rows.append(dict(episode_index=eid, length=n, sample_length=samples, task=source['source_task'],
                         path=str(path), videos=videos, instruction=source['task']))
        if vectors is not None:
            rows[-1].update(episode_index=len(rows) - 1, source_split=root.name, source_episode_index=eid)
            np.stack((values['state'], values['action']), axis=1).astype('<f4').tofile(vectors)
        if instruction_source == 'seen':
            path = Path(source['instruction'])
            texts = json.loads(path.read_bytes()).get('seen')
            if (not isinstance(texts, list) or len(texts) != 100 or
                    any(not isinstance(text, str) or not text.strip() for text in texts)):
                raise ValueError(f'Expected 100 valid seen instructions: {path}')
            rows[-1]['seen_instructions'] = texts
    if sum(row['length'] for row in rows[first_episode:]) != info['total_frames']:
        raise ValueError(f'EEF total frame count mismatch: {root}')


def prepare(dataset_root, cache_root, cot_root=None, image_input_mode='composite', instruction_source='default',
            cot_profile='groundingpi_target_only', include_random=False, action_representation='abs'):
    if action_representation not in pim.ACTION_REPRESENTATIONS:
        raise ValueError(f'Unsupported action_representation: {action_representation}')
    relative = action_representation == 'state_rel_so3'
    if cot_profile == 'pim_bbox_motion' and (not relative or cot_root is None or image_input_mode != 'multi_view'):
        raise ValueError('PIM boxes and motion require multi_view, state_rel_so3 and general annotations')
    if cot_profile not in COT_PROFILES or (cot_profile == 'groundingpi_extended' and (cot_root is None or image_input_mode not in ('composite', 'multi_view'))):
        raise ValueError('Extended CoT requires annotations and composite or multi_view images')
    if instruction_source not in ('default', 'seen'):
        raise ValueError(f'Unsupported instruction_source: {instruction_source}')
    if image_input_mode not in ('composite', 'separate', 'multi_view'):
        raise ValueError(f'Unsupported image_input_mode: {image_input_mode}')
    if include_random and cot_root is not None:
        raise ValueError('Randomized EEF episodes have no source-aligned CoT annotations')
    base, cache = Path(dataset_root).resolve(), Path(cache_root).resolve()
    protected = [base] + ([Path(cot_root).resolve()] if cot_root is not None else [])
    if any(cache == p or p in cache.parents or cache in p.parents for p in protected):
        raise ValueError('Source datasets and writable cache must be separate')
    roots = [base / 'clean', base / 'random'] if include_random else [base / 'clean']
    splits, fingerprints = {}, []
    for root in roots:
        sources = [json.loads(line) for line in (root / 'source_episodes.jsonl').read_text().splitlines()]
        if len({int(row['episode_index']) for row in sources}) != len(sources):
            raise ValueError(f'Duplicate EEF source episode IDs: {root}')
        paths = [Path(row['instruction']) for row in sources] if instruction_source == 'seen' else []
        fingerprints.append(source_fingerprint(root, cot_root, image_input_mode, paths, cot_profile))
        splits[root] = sources
    fingerprint = hashlib.sha256(''.join(fingerprints).encode()).hexdigest() if include_random else fingerprints[0]
    cache_vectors = include_random or relative
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / 'prepare.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        index_path = cache / 'index.json'
        vector_path = cache / 'state_action.f32'
        if index_path.exists():
            saved = json.loads(index_path.read_text())
            if (saved.get('source_fingerprint') != fingerprint
                    or saved.get('action_representation', 'abs') != action_representation
                    or saved.get('image_input_mode', 'composite') != image_input_mode):
                raise ValueError('EEF/CoT source changed; choose a new cache directory')
            if not (cache / 'dataset_statistics.json').is_file():
                raise ValueError('Missing EEF statistics; choose a new cache directory')
            if cache_vectors and vector_path.stat().st_size != saved['total_frames'] * 2 * 20 * 4:
                raise ValueError('Invalid EEF state/action cache size')
            return saved
        cot = CoTAnnotations(cot_root, splits[roots[0]], image_input_mode, cot_profile) if cot_root is not None else None
        cot_eligible = cot.validate(cache) if cot is not None else 0
        rows, moments = [], {key: [] for key in ('state', 'action')}
        # Shuffled batches span many large parquet shards. Share a read-only float32
        # state/action table across workers, in the same episode order as the index.
        temporary = vector_path.with_suffix('.tmp')
        with (TemporaryFile(dir=cache) if relative else nullcontext(None)) as relative_file:
            with (temporary.open('wb') if cache_vectors else nullcontext(None)) as vectors:
                for root, sources in splits.items():
                    _index_split(root, sources, instruction_source, rows, moments, vectors, relative_file)
            if relative:
                # Exact equal-weight PIM quantiles over valid chunk targets. Process one column at a time.
                targets = np.memmap(relative_file, dtype=np.float32, mode='r').reshape(-1, 20)
                q01, q99 = np.array([np.quantile(col, [0.01, 0.99], method='interpolated_inverted_cdf')
                                     for col in targets.T]).T
                del targets
        if cache_vectors:
            temporary.replace(vector_path)
        stats = {}
        for key, items in moments.items():
            count = sum(v[0] for v in items)
            mean = sum(v[3] for v in items) / count
            stat = dict(min=np.min([v[1] for v in items], axis=0), max=np.max([v[2] for v in items], axis=0),
                        mean=mean, std=np.sqrt(np.maximum(sum(v[4] for v in items) / count - mean**2, 0)))
            if relative and key == 'action':
                stat.update(q01=q01, q99=q99)
            if not relative:
                for name, value in (('min', -1), ('max', 1), ('mean', 0), ('std', 1)):
                    stat[name][ROTATION_DIMS] = value
            stats[key] = {name: value.tolist() for name, value in stat.items()}
            if relative:
                dims = pim.XYZ_DIMS + ROTATION_DIMS if key == 'action' else []
                stats[key].update(pim.norm_bounds(stat, dims))
        total_frames = sum(row['length'] for row in rows)
        image_hw = [384, 320] if image_input_mode == 'composite' else [240, 320]
        result = dict(source=str(base if include_random else roots[0]), source_fingerprint=fingerprint, episodes=rows, total_frames=total_frames,
                      total_samples=sum(row['sample_length'] for row in rows), action_dim=20, state_dim=20, action_horizon=32,
                      image_hw=image_hw, quaternion_order='wxyz', cot_root=str(Path(cot_root).resolve()) if cot else None,
                      cot_episode_mapping=cot.mapping if cot else {}, cot_eligible_frames=cot_eligible,
                      cot_coordinate_frame=cot_frame(image_input_mode) if cot else None,
                      image_input_mode=image_input_mode, instruction_source=instruction_source)
        if cot and image_input_mode == 'multi_view':
            result.update(cot_prompt=cot.aux_prompt, cot_file='cot.arrow')
            if cot_profile == 'pim_bbox_motion':
                result.update(cot_coordinate_frame=ROBOTWIN_BBOX_MOTION_FRAME, bbox_stats=cot.bbox_stats)
        if relative:
            result['action_representation'] = action_representation
            stats['action_representation'] = action_representation
        if image_input_mode == 'multi_view':
            del result['image_hw']  # Each view is resized by aspect ratio.
        if cache_vectors:
            result['source_splits'] = [root.name for root in roots]
            result['state_action_file'] = vector_path.name
        if cot_profile != 'groundingpi_target_only':
            result['cot_profile'] = cot_profile
        write_json(cache / 'dataset_statistics.json', {'robotwin_eef': dict(**stats, num_trajectories=len(rows), num_transitions=result['total_samples'])})
        write_json(index_path, result)
        return result


class RobotwinEEFLeRobotDataset(Dataset):
    def __init__(self, data_cfg, training=True):
        self.data_cfg, self.training = data_cfg, training
        self.index = json.loads((Path(data_cfg.data_root_dir) / 'index.json').read_text())
        self.episodes = self.index['episodes']
        self.fps = float(self.index.get('fps', 50))
        self.stats_key = self.index.get('stats_key', 'robotwin_eef')
        self.action_representation = getattr(data_cfg, 'action_representation', 'abs')
        if self.action_representation != self.index.get('action_representation', 'abs'):
            raise ValueError('Dataset config and prepared action_representation disagree')
        if self.fps <= 0 or not np.isfinite(self.fps) or float(getattr(data_cfg, 'fps', self.fps)) != self.fps:
            raise ValueError('Dataset FPS must match the prepared index')
        self.ode_start = bool(getattr(data_cfg, "ode_start", False))
        if self.ode_start and self.action_representation != "state_rel_so3":
            raise ValueError("ODE start requires chunk-relative PIM actions")
        self.vectors = None
        if bool(getattr(data_cfg, 'include_random', False)) != ('random' in self.index.get('source_splits', [])):
            raise ValueError('Dataset config and prepared EEF source splits disagree')
        if 'state_action_file' in self.index:
            self.vectors = np.memmap(Path(data_cfg.data_root_dir) / self.index['state_action_file'],
                                     mode='r', dtype='<f4', shape=(self.index['total_frames'], 2, 20))
            self.frame_starts = np.cumsum([0] + [ep['length'] for ep in self.episodes])
        self.instruction_source = getattr(data_cfg, 'instruction_source', 'default')
        if self.instruction_source != self.index.get('instruction_source', 'default'):
            raise ValueError('Dataset config and prepared instruction_source disagree')
        self.ends = np.cumsum([r.get('sample_length', r['length']-1) for r in self.episodes]).tolist()
        self.stats = json.loads((Path(data_cfg.data_root_dir) / 'dataset_statistics.json').read_text())
        self.tables = ShardCache(['episode_index', 'frame_index', 'observation.state', 'action'])
        self.color_jitter = float(getattr(data_cfg, 'color_jitter', 0))
        self.filter_static_segments = bool(getattr(data_cfg, 'filter_static_segments', False))
        self.threshold = float(getattr(data_cfg, 'static_segment_threshold', 1e-5))
        self.retries = int(getattr(data_cfg, 'max_static_retry', 3))
        if not 0 <= self.color_jitter <= 1 or self.threshold <= 0 or self.retries < 0:
            raise ValueError('Invalid augmentation/resampling settings')
        self.history_frames = int(getattr(data_cfg, 'history_frames', 0))
        self.history_stride = int(getattr(data_cfg, 'history_stride', 40))
        self.history_padding = getattr(data_cfg, 'history_padding', 'current_in_place')
        image_frame_indices(0, self.history_frames, self.history_stride, self.history_padding)
        if self.history_frames and getattr(data_cfg, 'image_input_mode', 'composite') != 'composite':
            raise ValueError('History requires composite images')
        self.cot = None
        profile = getattr(data_cfg, 'cot_profile', 'groundingpi_target_only')
        if profile != self.index.get('cot_profile', 'groundingpi_target_only'):
            raise ValueError('Dataset config and prepared cot_profile disagree')
        self.cot_answers = None
        self.bbox_motion = profile == 'pim_bbox_motion'
        if self.bbox_motion and (not self.index.get('cot_file') or self.vectors is None):
            raise ValueError('Missing RoboTwin motion cache')
        if self.index.get('cot_file'):
            import pyarrow as pa
            mapped = pa.memory_map(str(Path(data_cfg.data_root_dir) / self.index['cot_file']), 'r')
            self.cot_answers = pa.ipc.open_file(mapped).read_all().column('cot')
            self.cot_offsets = {ep['episode_index']: end - ep['sample_length']
                                for ep, end in zip(self.episodes, self.ends)}
            expected_frame = ROBOTWIN_BBOX_MOTION_FRAME if self.bbox_motion else MULTIVIEW_FRAME
            if len(self.cot_answers) != len(self) or self.index['cot_coordinate_frame'] != expected_frame:
                raise ValueError('Invalid multi-view CoT cache')
        elif self.index['cot_root']:
            source = Path(self.index['source']) / 'source_episodes.jsonl'
            self.cot = CoTAnnotations(self.index['cot_root'], [json.loads(s) for s in source.read_text().splitlines()],
                                      self.index.get('image_input_mode', 'composite'), profile)
        self.image_input_mode = getattr(data_cfg, 'image_input_mode', self.index.get('image_input_mode', 'composite'))
        if self.image_input_mode != self.index.get('image_input_mode', 'composite'):
            raise ValueError('Dataset config and prepared image_input_mode disagree')

    def __len__(self):
        return self.ends[-1]

    def save_dataset_statistics(self, path):
        write_json(path, self.stats)

    def _window(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        ei = bisect.bisect_right(self.ends, index)
        ep = self.episodes[ei]
        frame = index - (self.ends[ei-1] if ei else 0)
        if self.vectors is not None:
            vectors = self.vectors[self.frame_starts[ei]:self.frame_starts[ei+1]]
            return ep, frame, vectors[:, 0], vectors[:, 1]
        rows = self.tables.episode(Path(ep['path']), ep['episode_index'])
        return ep, frame, rows['observation.state'].to_numpy(), rows.action.to_numpy()

    def _static(self, window):
        _, frame, states, actions = window
        stats = self.stats[self.stats_key]['state']
        scale = np.maximum(np.asarray(stats['max'])-np.asarray(stats['min']), EPS)
        # The final transition target can exceed the observed-state range; do not clip it.
        delta = actions[frame] - states[frame]
        return np.max(2*np.abs(delta)/scale) < self.threshold

    def __getitem__(self, index):
        from starVLA.dataloader.gr00t_lerobot.video import get_frames_by_timestamps
        window = self._window(index)
        if self.training and self.filter_static_segments and self._static(window):
            for _ in range(self.retries):
                candidate = self._window(random.randrange(len(self)))
                if not self._static(candidate):
                    window = candidate
                    break
        ep, frame, states, actions = window
        indices = image_frame_indices(frame, self.history_frames, self.history_stride, self.history_padding)
        unique = sorted(set(indices))
        decoded = {cam: get_frames_by_timestamps(ep['videos'][cam]['path'],
                   [ep['videos'][cam]['start'] + min(step, ep['videos'][cam].get('frames', ep['length'])-1) / self.fps
                    for step in unique], video_backend='pyav')
                   for cam in CAMERAS}
        frames = {step: [Image.fromarray(decoded[cam][i]) for cam in CAMERAS]
                  for i, step in enumerate(unique)}
        if self.image_input_mode == 'multi_view':
            image_sample = [pim.resize_to_grid(image.convert('RGB')) for image in frames[frame]]
        elif self.image_input_mode == 'separate':
            image_sample = [image.convert('RGB').resize((320, 240), Image.Resampling.BILINEAR)
                            for image in frames[frame]]
        else:
            composites = {step: compose_image(images) for step, images in frames.items()}
            image_sample = [composites[step] for step in indices]
        if self.training and self.color_jitter:
            for enhance in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
                factor = random.uniform(1-self.color_jitter, 1+self.color_jitter)
                image_sample = [enhance(image).enhance(factor) for image in image_sample]
        reference = np.asarray(actions[frame-1] if frame else states[frame]) if self.ode_start else None
        positions = frame + np.arange(32)
        samples = ep.get('sample_length', ep['length']-1)
        valid = positions < samples
        actions = np.stack(actions[np.minimum(positions, samples-1)])
        stats = self.stats[self.stats_key]
        state = np.asarray(states[frame])[None]
        if self.bbox_motion:
            motion = motion_answer(state[0], actions, valid)
        if self.action_representation == 'state_rel_so3':
            # Match the float64 reference rotation used to fit the quantiles, including stationary arms.
            actions = pim.abs_to_state_rel_so3(actions, state.astype(np.float64), pim.ARMS)
            actions = pim.normalize(actions, stats['action'])
            actions[~valid] = 0
            state = pim.normalize(state, stats['state'])
        else:
            actions = normalize(actions, stats['action'])
            state = normalize(state, stats['state'])
        result = dict(image=image_sample, state=state, action=actions, action_mask=valid, lang=ep['instruction'],
                      episode_index=ep['episode_index'], frame_index=frame)
        if self.ode_start:
            result['ode_start'] = pim_ode_start(reference, states[frame], stats['action'])
        if self.image_input_mode == 'multi_view':
            result['image_labels'] = [pim.DEFAULT_IMAGE_LABEL_FORMAT.format(index=i, view=pim.VIEW_LABELS[view])
                                      for i, view in enumerate(pim.VIEWS, 1)]
        if self.cot_answers is not None:
            # Use the actually selected window even if the static segment filter resampled it.
            offset = self.cot_offsets[ep['episode_index']] + frame
            answer = self.cot_answers[offset].as_py()
            if self.bbox_motion:
                result['cot_has_bbox'] = bool(answer)
                answer = f'{answer}\n{motion}' if answer else motion
            result.update(cot=answer, cot_coordinate_frame=self.index['cot_coordinate_frame'])
        elif self.cot is not None:
            result.update(self.cot.sample(ep['episode_index'], frame))
        if self.instruction_source == 'seen':
            texts = ep['seen_instructions']
            result['lang'] = random.choice(texts) if self.training else texts[0]
        return result


def get_vla_dataset(data_cfg, training=True, **kwargs):
    return RobotwinEEFLeRobotDataset(data_cfg, training=training)
