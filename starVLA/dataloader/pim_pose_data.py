"""Join ready_v0_0 head extrinsics to source shards before sorting or pruning frames."""
import csv
import logging
from pathlib import Path

import numpy as np


def prepare_head_poses(source, subsets):
    """Store only the row-group lookups needed by this source in the cache build plan."""
    directory = Path(source['head_pose_dir'])
    parent = Path(source['path']).parent
    roots = {Path(m['root']).relative_to(parent): m for m in subsets}
    with (directory / 'manifest.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            shard = Path(row['source_shard'])
            # v0_0 shards are rooted at <subset>/data/chunk-NNN/file-NNN.parquet.
            root = Path(row['source_shard'].rsplit('/data/', 1)[0])
            if root not in roots:
                continue
            meta = roots[root]
            head = meta['cameras']['head']
            if not head or row['view'] != 'head' or row['source_video_key'] != f'observation.images.{head}':
                raise ValueError(f'{shard}: camera pose does not match the selected head view')
            key = str(shard.relative_to(root))
            shards = meta.setdefault('head_pose_shards', {})
            n = int(row['rows'])
            group = int(row['row_group'])
            if key in shards or group < 0 or int(row['stop']) - int(row['start']) != n:
                raise ValueError(f'{shard}: duplicate or invalid head pose mapping')
            shards[key] = (str(directory / row['merged_file']), group, row['extrinsics_column'], n)
    missing = []
    for meta in subsets:
        if meta.get('head_pose_shards'):
            meta['has_head_pose'] = True
        else:
            missing.append(meta['root'])
    if len(missing) == len(subsets):
        raise ValueError(f"No head pose mapping in {directory} for {source['path']}")
    if missing:
        logging.getLogger(__name__).warning(
            'No head poses for %d subsets. Keeping other labels. First missing roots: %s', len(missing), missing[:3])


def read_head_poses(meta, path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    key = str(path.relative_to(meta['root']))
    if key not in meta['head_pose_shards']:
        raise ValueError(f'{path}: missing head pose mapping')
    file, group, column, expected = meta['head_pose_shards'][key]
    with pq.ParquetFile(file) as poses:
        if (expected != rows or group >= poses.num_row_groups
                or poses.metadata.row_group(group).num_rows != rows):
            raise ValueError(f'{path}: head pose row count mismatch')
        values = poses.read_row_group(group, columns=[column], use_threads=False).column(column).combine_chunks()
    if not pa.types.is_fixed_size_list(values.type) or values.type.list_size != 7:
        raise ValueError(f'{path}: expected seven XYZ WXYZ values per frame')
    # Child nulls (AgiBot) and whole missing lists must never shift subsequent frames.
    data = values.values.to_numpy(zero_copy_only=False).reshape(rows, 7)
    if values.null_count:
        data = data.copy()
        data[values.is_null().to_numpy(zero_copy_only=False)] = np.nan
    return data
