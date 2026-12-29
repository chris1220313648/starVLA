"""Summarize rank-local waits and worker CPU wall times after both treatments."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def report(root, world):
    summary = {}
    reference = None
    for variant in ('pf2', 'pf4'):
        runs = [json.loads((root / variant / f'rank{i}.json').read_text()) for i in range(world)]
        identity = []
        for rank, run in enumerate(runs):
            if (run['rank'], run['world_size'], run['variant'], len(run['steps'])) != (rank, world, variant, 120):
                raise ValueError(f'Unexpected benchmark output for {rank}')
            identity.append((run['initial_digest'], [s['fingerprint'] for s in run['steps']]))
        if reference is not None and reference != identity:
            raise ValueError('Initial weights or sampled inputs differ between treatments')
        reference = identity
        rows = []
        sources = defaultdict(Counter)
        for group in zip(*(r['steps'] for r in runs)):
            rank = max(range(world), key=lambda i: group[i]['data_s'])
            slow = group[rank]
            rows.append(dict(step=slow['step'], rank=rank, max_data_s=slow['data_s'],
                             max_wall_s=max(s['wall_s'] for s in group), sources=slow['sources']))
            if slow['step'] > 20:
                for r in group:
                    for name, values in r['sources'].items():
                        sources[name].update(values)
        (root / variant / 'max_wait.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        waits = [r['max_data_s'] for r in rows[20:]]
        elapsed = max(r['elapsed_s'] for r in runs)
        summary[variant] = dict(samples_per_s=runs[0]['global_batch'] * 100 / elapsed,
                                max_data_p50_p95_p99_max_s=np.percentile(waits, [50, 95, 99, 100]).tolist(),
                                steps_wait_over_1s=sum(t > 1 for t in waits),
                                worker_seconds_and_counts=sources)
    summary['throughput_change_pct'] = 100 * (summary['pf4']['samples_per_s']/summary['pf2']['samples_per_s'] - 1)
    output = json.dumps(summary, indent=2, allow_nan=False)
    (root / 'comparison.json').write_text(output)
    print(output)


if __name__ == '__main__':
    report(Path(sys.argv[1]), int(sys.argv[2]))
