"""Stage a verified PIM cache to local shared memory without requiring rsync."""
import fcntl
import json
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from compute_norm_stats import CONTROLS, MANIFEST, lowdim_files, sha256


def _copy(source, target, digest):
    # Replace atomically, so an interrupted copy never overwrites a mapped array.
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        pending = Path(stream.name)
    try:
        shutil.copyfile(source, pending)
        if sha256(pending) != digest:
            raise ValueError(f'Checksum mismatch staging {source}')
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


def stage(source, dest):
    source = source.resolve(strict=True)
    if source == dest.resolve():
        raise ValueError('Use a separate local cache destination')
    manifest = json.loads((source / MANIFEST).read_text())
    index = json.loads((source / 'index.json').read_text())
    marker = json.loads((source / 'lowdim/COMPLETE').read_text())
    files = manifest['files']
    paths = [p.relative_to(source) for p in lowdim_files(source, index)]
    if (marker['fingerprint'] != index['fingerprint']
            or sum(files[p.name][0] for p in paths) != marker['bytes']):
        raise ValueError(f'Incomplete lowdim cache at {source}')

    def stale(path):
        local = dest / path
        size, _, digest = files[path.name]
        return not local.is_file() or local.stat().st_size != size or sha256(local) != digest

    def copy(path):
        _copy(source / path, dest / path, files[path.name][2])

    (dest / 'lowdim').mkdir(parents=True, exist_ok=True)
    with (dest / '.stage.lock').open('a') as lock, ThreadPoolExecutor(8) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX)
        todo = [p for p, changed in zip(paths, pool.map(stale, paths)) if changed]
        size = sum(files[p.name][0] for p in todo)
        # WeightedFrameOrder also uses /dev/shm for one uint32 array per source.
        reserve = 4 * index['total_frames'] + 1024**3
        if size + reserve > shutil.disk_usage(dest).free:
            raise OSError(f'Need {size + reserve:,} free bytes for lowdim and frame orders at {dest}')
        print(f'[data] Staging {len(todo)} files ({size:,} bytes) to {dest}', flush=True)
        (dest / 'lowdim/COMPLETE').unlink(missing_ok=True)
        list(pool.map(copy, todo))
        # CONTROLS ends in lowdim/COMPLETE. Never publish it before verification.
        for name in CONTROLS:
            _copy(source / name, dest / name, manifest['controls'][name])
    print(f'[data] Ready: {index["total_frames"]:,} frames, {index["fingerprint"]}', flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(f'Usage: {sys.argv[0]} SOURCE_VERSION_DIR LOCAL_DIR')
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
