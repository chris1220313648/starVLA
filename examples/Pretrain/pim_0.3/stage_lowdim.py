"""Mirror a finalized PIM lowdim version to node-local storage, copying only missing or changed files.

Reuse local files if their size and checksum match the prepared version. Verify new
copies before publishing COMPLETE. Video paths stay on shared storage.
"""
import os
import json
import shutil
import subprocess
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from compute_norm_stats import MANIFEST, CONTROLS, lowdim_files, sha256

STREAMS = 4  # parallel rsync processes for the bulk copy
RESERVE = 1024**3


def stage(source, dest):
    source = source.resolve(strict=True)
    if source == dest.resolve():
        sys.exit('stage_lowdim: source and local destination must differ')
    manifest = json.loads((source / MANIFEST).read_text())
    index = json.loads((source / 'index.json').read_text())
    marker = json.loads((source / 'lowdim/COMPLETE').read_text())
    if marker['fingerprint'] != index['fingerprint']:
        sys.exit(f'stage_lowdim: {source} is not finalized. Run compute_norm_stats.py')
    files = manifest['files']
    sizes = {str(p.relative_to(source)): files[p.name][0] for p in lowdim_files(source, index)}
    if sum(sizes.values()) != marker['bytes']:
        sys.exit(f'stage_lowdim: {source}/lowdim sizes differ from COMPLETE')

    dest.mkdir(parents=True, exist_ok=True)

    def stale(name):
        local = dest / name
        return (not local.is_file() or local.stat().st_size != sizes[name]
                or sha256(local) != files[local.name][2])

    def copy(paths):
        subprocess.run(['rsync', '-aI', '--files-from=-', f'{source}/', f'{dest}/'],
                       input='\n'.join(paths) + '\n', text=True, check=True)

    complete = dest / 'lowdim/COMPLETE'
    with ThreadPoolExecutor(STREAMS) as pool:
        todo = [n for n, changed in zip(sizes, pool.map(stale, sizes)) if changed]
        missing = sum(sizes[n] for n in todo)
        if missing + RESERVE > shutil.disk_usage(dest).free:
            sys.exit(f'stage_lowdim: {missing:,} bytes to copy do not fit in {dest}')
        complete.unlink(missing_ok=True)
        print(json.dumps(dict(status='copying', destination=str(dest), files=len(todo), bytes_to_copy=missing)), flush=True)
        chunks = (todo[i::STREAMS] for i in range(min(STREAMS, len(todo))))
        list(pool.map(copy, chunks))
        if any(pool.map(stale, todo)):
            sys.exit('stage_lowdim: copied file checksum mismatch. Check shared storage and run compute_norm_stats.py')

    # CONTROLS ends with COMPLETE. Publish each file only after verifying its copy.
    for name in CONTROLS:
        path = dest / name
        pending = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
        shutil.copyfile(source / name, pending)
        if sha256(pending) != manifest['controls'][name]:
            pending.unlink()
            sys.exit(f'stage_lowdim: copied {name} checksum mismatch')
        pending.replace(path)
    print(json.dumps(dict(status='ready', destination=str(dest), fingerprint=index['fingerprint'],
                          subsets=sum(len(s["subsets"]) for s in index["sources"]),
                          frames=index['total_frames'], copied_bytes=missing)), flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(f'Usage: {sys.argv[0]} SOURCE_VERSION_DIR LOCAL_DIR')
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
