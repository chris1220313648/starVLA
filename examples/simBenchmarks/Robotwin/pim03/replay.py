"""Replay terminal simulator crashes on the original checkpoint and cached scenes."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from examples.simBenchmarks.Robotwin.pim03.compare import SUITES, missing_shards, read
from examples.simBenchmarks.Robotwin.pim03.report import export, sha256


def recovered_records(folder, item_id, missing):
    result = read(folder / 'result.json')
    files = list((folder / 'queue/completed').glob('item-*.json'))
    if len(files) != 1 or result['result']['state'] != 'complete':
        raise ValueError(f'Incomplete recovery for {item_id}')
    item = read(files[0])
    if item['item_id'] != item_id or item['metadata'].get('failed'):
        raise ValueError(f'Failed or mismatched replay for {item_id}')
    records = {r['record_id']: r['success'] for r in item['records'] if 'seed' in r['metadata']}
    if len(records) != 10 or records != result['record_success'] or not set(missing) <= records.keys():
        raise ValueError(f'Incomplete scene coverage for {item_id}')
    return {key: records[key] for key in missing}


def replay(source, experiment, policy, sdk, role, prior=None):
    root = source / 'eval'
    jobs = [(suite, *shard) for suite in SUITES for shard in missing_shards(root, suite)]
    if not jobs:
        return
    provenance = read(root / 'provenance.json')
    if read(root / 'seed-hashes.json') != read(experiment / 'eval/seed-hashes.json'):
        raise ValueError('Replay scene hashes differ')
    if sha256(Path(provenance['policy_path'])) != provenance['policy_sha256']:
        raise ValueError('Replay action policy changed')
    if prior is not None:
        # Preserve the exact same recovered outcomes used in the first paired report.
        remaining = []
        for job in jobs:
            _, _, item_id, missing = job
            old = prior / item_id / 'recovered.json'
            if not old.is_file():
                remaining.append(job)
                continue
            patch = read(old)
            if (patch['checkpoint_sha256'] != provenance['checkpoint_sha256']
                    or patch['records'] != recovered_records(old.parent, item_id, missing)):
                raise ValueError(f'Invalid earlier recovery for {item_id}')
            dest = experiment / 'replays' / role / item_id
            dest.mkdir(parents=True, exist_ok=False)
            (dest / 'recovered.json').write_text(json.dumps(dict(patch, source=str(old)), indent=2) + '\n')
        jobs = remaining
        if not jobs:
            return
    if role != 'cot':
        policy = policy / role
        export(source / 'train', policy)
    checkpoint = policy / 'final_model/pytorch_model.pt'
    if sha256(checkpoint) != provenance['checkpoint_sha256']:
        raise ValueError('Replay checkpoint differs from evaluated checkpoint')
    cwd = Path(read(root / 'policy.json')['cwd'])
    kit = Path(os.environ['ROBOSCOPE_KIT_ROOT'])
    # Use the current manifest's isolated worker interpreter and verified seed cache.
    manifest = experiment / 'eval/manifest.json'
    previous, current = read(root / 'manifest.json'), read(manifest)
    for m in (previous, current):
        for key in ('benchmark_python', 'seed_cache_dir'):
            del m['runtime'][key]
    if previous != current:
        raise ValueError('Scene protocol changed since original evaluation')

    def one(gpu, job):
        suite, ordinal, item_id, missing = job
        output = experiment / 'replays' / role / item_id
        output.mkdir(parents=True, exist_ok=False)
        marker = str(output / 'parity-{pid}.json')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), STARVLA_ROOT=str(cwd),
                   PYTHONPATH=os.pathsep.join([str(kit/'packages/roboscope-kit/src'), str(cwd)]),
                   GROUNDINGPI_VERIFY_PATH=marker, ROBOTWIN_INSTRUCTION_SEED_LIMIT='100',
                   ROBOTWIN_SHARED_ENGINE='0', TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1',
                   TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        command = [str(sdk), '-m', 'roboscope_kit.runtime.benchmark', '--benchmark', 'robotwin',
                   '--suite', suite, '--checkpoint-source', str(checkpoint), '--benchmark-manifest', str(manifest),
                   '--policy-config', str(root / 'policy.json'), '--output-dir', str(output), '--episodes', '20',
                   '--shard-index', str(ordinal), '--shard-count', '100', '--replicas', '1', '--concurrency', '1']
        with (output / 'replay.log').open('w') as log:
            subprocess.run(command, env=env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, check=True)
        if not any(read(p).get('native_inference_parity') for p in output.glob('parity-*.json')):
            raise ValueError(f'Missing policy parity for {item_id}')
        patch = dict(checkpoint_sha256=provenance['checkpoint_sha256'], command=command,
                     records=recovered_records(output, item_id, missing))
        (output / 'recovered.json').write_text(json.dumps(patch, indent=2) + '\n')

    with ThreadPoolExecutor(max_workers=8) as pool:
        for i in range(0, len(jobs), 8):
            list(pool.map(one, range(8), jobs[i:i+8]))


if __name__ == '__main__':
    baseline, experiment, policy, sdk = map(Path, sys.argv[1:])
    extended = os.environ.get('PIM_ROBOTWIN_EXTENDED')
    previous = Path(extended) / 'replays' if extended else None
    replay(baseline, experiment, policy, sdk, 'baseline', previous / 'baseline' if previous else None)
    if previous:
        replay(Path(extended), experiment, policy, sdk, 'extended', previous / 'cot')
    replay(experiment, experiment, policy, sdk, 'cot')
