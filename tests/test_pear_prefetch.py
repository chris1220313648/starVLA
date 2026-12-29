import json
import runpy
from pathlib import Path

import pytest


def test_prefetch_report(tmp_path):
    script = Path(__file__).resolve().parents[1] / 'examples/Pretrain/pim_0.3_cot_noagibot/report_prefetch.py'
    report = runpy.run_path(str(script))['report']
    for variant, elapsed in [('pf2', 400), ('pf4', 320)]:
        (tmp_path / variant).mkdir()
        for rank in range(2):
            steps = [dict(step=i, fingerprint=str(i), sources={'droid': {'views': 3}},
                          data_s=99 if i <= 20 else rank * .1, wall_s=4.) for i in range(1, 121)]
            trace = dict(rank=rank, world_size=2, global_batch=130, variant=variant,
                         initial_digest='weights', steps=steps, elapsed_s=elapsed)
            path = tmp_path / variant / f'rank{rank}.json'
            path.write_text(json.dumps(trace))
    report(tmp_path, 2)
    stats = json.loads((tmp_path / 'comparison.json').read_text())
    assert stats['throughput_change_pct'] == pytest.approx(25)
    assert stats['pf2']['max_data_p50_p95_p99_max_s'] == [.1] * 4
    assert stats['pf4']['worker_seconds_and_counts']['droid']['views'] == 600
    waits = (tmp_path / 'pf4/max_wait.jsonl').read_text().splitlines()
    assert json.loads(waits[-1])['rank'] == 1
    steps[-1]['fingerprint'] = 'other'
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match='inputs differ'):
        report(tmp_path, 2)
