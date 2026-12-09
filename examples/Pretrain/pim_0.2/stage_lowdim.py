"""Mirror a finalized PIM lowdim version to node-local storage, copying only missing or changed files.

rsync compares size + mtime, so an empty destination gets everything, a partial one gets the rest
and a complete one gets nothing. Files are renamed into place only when fully copied, so a killed
copy resumes where it stopped. Video paths stay on shared storage. When the node is short of space,
other versions' copies next to this one are deleted, least recently used first.
"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

CONTROLS = ('index.json', 'dataset_statistics.json', 'lowdim/COMPLETE')
STREAMS = 4  # parallel rsync processes for the bulk copy
RESERVE = 1024**3


def rsync(source, dest):
    return subprocess.Popen(['rsync', '-a', '--files-from=-', f'{source}/', f'{dest}/'],
                            stdin=subprocess.PIPE, text=True)


def stage(source, dest):
    source = source.resolve(strict=True)
    index = json.loads((source / 'index.json').read_text())
    marker = json.loads((source / 'lowdim/COMPLETE').read_text())
    if marker['fingerprint'] != index['fingerprint']:
        sys.exit(f'stage_lowdim: {source} is not finalized for its index (the launcher writes it in its finalize step)')
    # Same key as v00_eef_lerobot.lowdim_paths. Files of sub-datasets no longer in the index are not copied.
    keys = [hashlib.sha1(m['root'].encode()).hexdigest()[:16] for s in index['sources'] for m in s['subsets']]
    names = [f'lowdim/{k}{ext}' for k in keys for ext in ('.npy', '.episodes.npz')]
    stamps = {n: (s.st_size, int(s.st_mtime)) for n in names for s in [(source / n).stat()]}
    sizes = {n: stamp[0] for n, stamp in stamps.items()}
    if sum(sizes.values()) != marker['bytes']:
        sys.exit(f'stage_lowdim: {source}/lowdim sizes differ from COMPLETE')

    dest.mkdir(parents=True, exist_ok=True)

    def stale(name):  # rsync's quick check: size or mtime differs
        local = dest / name
        return not local.exists() or (local.stat().st_size, int(local.stat().st_mtime)) != stamps[name]
    todo = [n for n in names if stale(n)]
    missing = sum(sizes[n] for n in todo)
    others = sorted((p for p in dest.parent.iterdir() if p.is_dir() and p != dest), key=lambda p: p.stat().st_mtime)
    while missing + RESERVE > shutil.disk_usage(dest).free and others:
        old = others.pop(0)
        print(json.dumps(dict(status='evicting', path=str(old))), flush=True)
        shutil.rmtree(old)
    if missing + RESERVE > shutil.disk_usage(dest).free:
        sys.exit(f'stage_lowdim: {missing:,} bytes to copy do not fit in {dest}')
    dest.touch()  # recency for eviction
    print(json.dumps(dict(status='copying', destination=str(dest), files=len(todo), bytes_to_copy=missing)), flush=True)
    jobs = []
    for chunk in (todo[i::STREAMS] for i in range(STREAMS)):
        job = rsync(source, dest)
        job.stdin.write('\n'.join(chunk) + '\n')
        job.stdin.close()
        jobs.append(job)
    if any([job.wait() for job in jobs]):
        sys.exit('stage_lowdim: rsync failed')
    # Controls last: once the new COMPLETE is visible, every file it covers is in place.
    controls = rsync(source, dest)
    controls.communicate('\n'.join(CONTROLS) + '\n')
    if controls.returncode or any((dest / n).stat().st_size != size for n, size in sizes.items()):
        sys.exit('stage_lowdim: staged files differ from the source')
    print(json.dumps(dict(status='ready', destination=str(dest), fingerprint=index['fingerprint'],
                          subsets=len(keys), frames=index['total_frames'], copied_bytes=missing)), flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(f'Usage: {sys.argv[0]} SOURCE_VERSION_DIR LOCAL_DIR')
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
