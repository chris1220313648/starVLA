"""Compare two or three complete, matched RoboScope local20 evaluations."""
import argparse
import json
from pathlib import Path

SUITES = ('demo_clean', 'demo_randomized')


def read(path):
    return json.loads(path.read_text())


def missing_shards(root, suite):
    """Only the SDK's crash placeholders lack an actual scene seed and step count."""
    files = sorted((root / suite / 'queue/completed').glob('item-*.json'))
    if len(files) != 100:
        raise ValueError(f'Expected 100 completed shards in {root / suite}')
    for path in files:
        item = read(path)
        if item['metadata'].get('failed'):
            missing = [r['record_id'] for r in item['records']
                       if r['steps'] == 0 and 'seed' not in r['metadata']]
            if missing:
                yield int(path.name.split('-')[1]), item['item_id'], missing


def results(root, suite, replay_root):
    data = read(root / suite / 'result.json')
    counts = data['result']
    tasks = {row['task']: row for row in data['official_result']['tasks']}
    records = data['record_success']
    if (counts['state'] != 'complete' or counts['episodes'] != 1000 or len(tasks) != 50
            or len(records) != 1000 or sum(records.values()) != counts['successes']):
        raise ValueError(f'Incomplete results for {root / suite}')
    for task, row in tasks.items():
        hits = [records[f'{suite}-{task}-episode-{idx:04d}'] for idx in range(20)]
        if row['episodes'] != 20 or sum(hits) != row['successes']:
            raise ValueError(f'Invalid scene counts for {suite}/{task}')
    replaced = 0
    for _, item_id, missing in missing_shards(root, suite):
        patch = read(replay_root / item_id / 'recovered.json')
        if (set(patch['records']) != set(missing)
                or patch['checkpoint_sha256'] != read(root / 'provenance.json')['checkpoint_sha256']):
            raise ValueError(f'Invalid recovery for {item_id}')
        for key in missing:
            if records[key] or not isinstance(patch['records'][key], bool):
                raise ValueError(f'Attempted to replace a valid episode {key}')
            records[key] = patch['records'][key]
        replaced += len(missing)
    return {task: sum(records[f'{suite}-{task}-episode-{idx:04d}'] for idx in range(20))
            for task in tasks}, replaced


def compare(baseline, experiment, extended=None):
    a, b = baseline / 'eval', experiment / 'eval'
    roots = [a, b]
    if extended:
        roots.append(extended / 'eval')
    for root in roots:
        summary = read(root / 'summary.json')
        if summary['state'] != 'complete' or set(summary['suites']) != set(SUITES):
            raise ValueError(f'Evaluation incomplete at {root}')
    seeds = read(a / 'seed-hashes.json')
    if not seeds or any(seeds != read(root / 'seed-hashes.json') for root in roots[1:]):
        raise ValueError('Scene seeds differ')
    before, *others = [read(root / 'provenance.json') for root in roots]
    for key in ('policy_sha256', 'episodes_per_task', 'concurrency', 'replicas'):
        if any(before[key] != after[key] for after in others):
            raise ValueError(f'Incompatible evaluation setting {key}')
    lines = ['# RoboTwin Clean post-training with auxiliary CoT', '',
             'RoboScope local20, step 42,960. Differences are in percentage points.', '',
             '| Suite | Task | Baseline | CoT | Difference |', '|---|---|---:|---:|---:|']
    if extended:
        lines[4:] = ['| Suite | Task | A · Action only | B · Extended | C · Boxes + motion | C − A | C − B |',
                     '|---|---|---:|---:|---:|---:|---:|']
    rows = []
    for suite in SUITES:
        left, n_base = results(a, suite, experiment / 'replays/baseline')
        right, n_cot = results(b, suite, experiment / 'replays/cot')
        if extended:
            prior, n_prior = results(extended / 'eval', suite, experiment / 'replays/extended')
            if prior.keys() != left.keys():
                raise ValueError('Extended CoT tasks differ')
        if left.keys() != right.keys() or any(f'seed-cache/{suite}/{task}.pkl' not in seeds for task in left):
            raise ValueError(f'Task or seed coverage differs for {suite}')
        for task in [None, *sorted(left)]:
            n = 1000 if task is None else 20
            x, y = [(sum(values.values()) if task is None else values[task]) / n for values in (left, right)]
            delta = round((y - x) * 100, 2)
            row = dict(suite=suite, task=task, episodes=n, baseline=x, cot=y, delta_pp=delta)
            if task is None:
                row.update(replayed_baseline=n_base, replayed_cot=n_cot)
            rows.append(row)
            label = task or '**Total**'
            if extended:
                z = (sum(prior.values()) if task is None else prior[task]) / n
                row.update(extended=z, delta_vs_extended_pp=round((y-z)*100, 2))
                if task is None:
                    row['replayed_extended'] = n_prior
                lines.append(f"| {suite} | {label} | {x:.1%} | {z:.1%} | {y:.1%} | "
                             f"{delta:+.1f} | {row['delta_vs_extended_pp']:+.1f} |")
            else:
                lines.append(f"| {suite} | {label} | {x:.1%} | {y:.1%} | {delta:+.1f} |")
    lines += ['', 'Crash placeholders replaced using the original checkpoint and scene seeds.', '']
    for row in rows:
        if row['task'] is None:
            extra = f", B {row['replayed_extended']}, C" if extended else ", CoT"
            lines.append(f"- {row['suite']} — baseline {row['replayed_baseline']}{extra} {row['replayed_cot']}")
    if extended:
        lines += ['', 'C changes the public prompt, label selection and supervised text together.']
    (experiment / 'comparison.json').write_text(json.dumps(rows, indent=2) + '\n')
    (experiment / 'comparison.md').write_text('\n'.join(lines) + '\n')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('experiment', type=Path)
    parser.add_argument('--extended', type=Path)
    args = parser.parse_args()
    print([row for row in compare(args.baseline, args.experiment, args.extended) if row['task'] is None])
