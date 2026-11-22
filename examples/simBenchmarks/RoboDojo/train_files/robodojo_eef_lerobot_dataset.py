"""Read native RoboDojo EE16 LeRobot v3 actions as EEF20 training targets."""
from collections import defaultdict
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from examples.simBenchmarks.Robotwin.robotwin_eef import ROTATION_DIMS, eef20
from examples.simBenchmarks.Robotwin.train_files.robotwin_eef_dataset import write_json
from examples.simBenchmarks.Robotwin.train_files.robotwin_eef_lerobot_dataset import (
    CAMERAS, RobotwinEEFLeRobotDataset, ShardCache, episode_metadata, source_fingerprint,
)


def convert_ee16(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 16 or not np.isfinite(values).all():
        raise ValueError('Expected finite RoboDojo EE16 rows')
    for start in (3, 11):
        if not np.allclose(np.linalg.norm(values[:, start:start+4], axis=1), 1, atol=1e-3):
            raise ValueError('Expected unit wxyz quaternions')
    return eef20(values[:, :7], values[:, 8:15], values[:, 7], values[:, 15], quaternion_order='wxyz')


def prepare(dataset_root, cache_root):
    root, cache = Path(dataset_root).resolve(), Path(cache_root).resolve()
    if cache == root or root in cache.parents or cache in root.parents:
        raise ValueError('Source dataset and writable cache must be separate')
    info = json.loads((root / 'meta/info.json').read_text())
    if info['codebase_version'] != 'v3.0' or info['fps'] != 25:
        raise ValueError('Expected RoboDojo EE LeRobot v3 at 25 FPS')
    names = [f'{arm}_{name}' for arm in ('l', 'r') for name in ('x', 'y', 'z', 'w', 'wx', 'wy', 'wz', 'g')]
    for key in ('observation.state', 'action'):
        feature = info['features'][key]
        if feature['shape'] != [16] or feature.get('names') not in (names, [names]):
            raise ValueError(f'Expected left/right xyz-wxyz-gripper column order: {key}')
    source_digest = source_fingerprint(root, None)
    fingerprint = hashlib.sha256(('robodojo-native-action-eef20-v1:' + source_digest).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / 'prepare.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        index_path, vector_path = cache / 'index.json', cache / 'state_action.f32'
        if index_path.exists():
            saved = json.loads(index_path.read_text())
            if saved.get('source_fingerprint') != fingerprint:
                raise ValueError('RoboDojo source changed; choose a new cache directory')
            if not (cache / 'dataset_statistics.json').is_file() or vector_path.stat().st_size != saved['total_frames'] * 2 * 20 * 4:
                raise ValueError('Incomplete RoboDojo cache; choose a new cache directory')
            return saved
        metadata = episode_metadata(root)
        if sorted(metadata) != list(range(info['total_episodes'])):
            raise ValueError('Episode IDs must be unique and contiguous')
        tasks = pd.read_parquet(root / 'meta/tasks.parquet')
        if 'task' not in tasks:
            tasks = tasks.rename_axis('task').reset_index()
        if (tasks.task_index.duplicated().any() or len(tasks) != info['total_tasks'] or
                not tasks.task.map(lambda x: isinstance(x, str) and bool(x.strip())).all()):
            raise ValueError('Invalid task IDs or language text')
        texts = dict(zip(tasks.task_index, tasks.task))
        expected_files = {root / info['data_path'].format(chunk_index=int(ep['data/chunk_index']),
                          file_index=int(ep['data/file_index'])) for ep in metadata.values()}
        if expected_files != set((root / 'data').rglob('*.parquet')):
            raise ValueError('Physical data shards differ from episode metadata')
        tables, rows, moments = ShardCache(), [], {'state': [], 'action': []}
        boundaries = defaultdict(list)
        temporary = vector_path.with_suffix('.tmp')
        offset = 0
        with temporary.open('wb') as vectors:
            for eid, ep in sorted(metadata.items()):
                n = int(ep['length'])
                path = root / info['data_path'].format(chunk_index=int(ep['data/chunk_index']), file_index=int(ep['data/file_index']))
                frame = tables.episode(path, eid)
                if n < 1 or len(frame) != n or int(ep['dataset_from_index']) != offset or int(ep['dataset_to_index']) != offset+n:
                    raise ValueError(f'Invalid episode length or dataset offsets: {eid}')
                np.testing.assert_array_equal(frame.frame_index, np.arange(n))
                np.testing.assert_array_equal(frame['index'], np.arange(offset, offset+n))
                np.testing.assert_allclose(frame.timestamp, np.arange(n)/25, atol=1e-5, rtol=1e-6)
                task_ids = frame.task_index.unique()
                if len(task_ids) != 1 or task_ids[0] not in texts or list(ep['tasks']) != [texts[task_ids[0]]]:
                    raise ValueError(f'Task metadata disagrees with frame table: {eid}')
                task_id = int(task_ids[0])
                values = {}
                for key, column in (('state', 'observation.state'), ('action', 'action')):
                    # Native actions are commanded targets, not the next measured state.
                    value = convert_ee16(np.stack(frame[column])).astype(np.float64)
                    values[key] = value
                    moments[key].append((n, value.min(0), value.max(0), value.sum(0), np.square(value).sum(0)))
                np.stack((values['state'], values['action']), axis=1).astype('<f4').tofile(vectors)
                videos = {}
                for cam in CAMERAS:
                    key = 'observation.images.' + cam
                    prefix = 'videos/' + key
                    video = root / info['video_path'].format(video_key=key, chunk_index=int(ep[prefix+'/chunk_index']), file_index=int(ep[prefix+'/file_index']))
                    if not video.is_file():
                        raise FileNotFoundError(video)
                    start, end = float(ep[prefix+'/from_timestamp']), float(ep[prefix+'/to_timestamp'])
                    video_frames = round((end-start)*25) if np.isfinite([start, end]).all() else 0
                    if (start < 0 or video_frames < 1 or video_frames not in (n, n-1) or
                            abs((end-start)*25-video_frames) > 1e-4):
                        raise ValueError(f'Bad video timestamps: episode {eid} {cam}')
                    # A few native videos omit the last frame; never decode the next episode.
                    videos[cam] = dict(path=str(video), start=start, frames=video_frames)
                    boundaries[str(video)].append(eid)
                rows.append(dict(episode_index=eid, length=n, sample_length=n, task=task_id,
                                 instruction=texts[task_id], path=str(path), videos=videos))
                boundaries[str(path)].append(eid)
                boundaries[f'task:{task_id}'].append(eid)
                offset += n
                if (eid+1) % 100 == 0:
                    print(f'Indexed {eid+1}/{len(metadata)} RoboDojo episodes', flush=True)
        if offset != info['total_frames'] or {ep['task'] for ep in rows} != set(texts):
            raise ValueError('Missing frames or training tasks')
        # Reject unreferenced rows, even when every referenced episode is valid.
        import pyarrow.parquet as pq
        if sum(pq.ParquetFile(path).metadata.num_rows for path in expected_files) != offset:
            raise ValueError('Frame tables contain unreferenced rows')
        stats = {}
        for key, items in moments.items():
            mean = sum(v[3] for v in items) / offset
            stat = dict(min=np.min([v[1] for v in items], axis=0), max=np.max([v[2] for v in items], axis=0),
                        mean=mean, std=np.sqrt(np.maximum(sum(v[4] for v in items)/offset-mean**2, 0)))
            for name, value in (('min', -1), ('max', 1), ('mean', 0), ('std', 1)):
                stat[name][ROTATION_DIMS] = value
            stats[key] = {name: value.tolist() for name, value in stat.items()}
        result = dict(dataset_kind='robodojo', source=str(root), source_fingerprint=fingerprint, fps=25,
                      episodes=rows, total_frames=offset, total_samples=offset, action_dim=20, state_dim=20,
                      action_horizon=32, image_hw=[384, 320], quaternion_order='wxyz', stats_key='robodojo_eef',
                      cot_root=None, image_input_mode='composite', instruction_source='default',
                      state_action_file=vector_path.name,
                      validation_episodes=sorted({eid for ids in boundaries.values() for eid in (ids[0], ids[len(ids)//2], ids[-1])}))
        if source_fingerprint(root, None) != source_digest:
            raise ValueError('Source changed while preparing RoboDojo cache')
        temporary.replace(vector_path)
        write_json(cache / 'dataset_statistics.json', {'robodojo_eef': dict(**stats, num_trajectories=len(rows), num_transitions=offset)})
        write_json(index_path, result)
        return result


def get_vla_dataset(data_cfg, training=True, **kwargs):
    dataset = RobotwinEEFLeRobotDataset(data_cfg, training=training)
    if dataset.index.get('dataset_kind') != 'robodojo' or dataset.fps != 25 or dataset.stats_key != 'robodojo_eef':
        raise ValueError('Expected a prepared RoboDojo EEF cache')
    return dataset
