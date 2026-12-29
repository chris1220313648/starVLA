"""CPU checks for the 8-GPU CoT timing report. Inputs are synthetic rank traces."""
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'examples/Pretrain/pim_0.3_cot_noagibot/report_infra_8g.py'
spec = importlib.util.spec_from_file_location('report_infra_8g', SCRIPT)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


@pytest.fixture
def trials(tmp_path):
    sm = ['unix,gpu,sm_active']
    for variant, start, duration in [('A', 1000, 2), ('B', 2000, 1.6), ('C', 3000, 1.5)]:
        folder = tmp_path / variant
        folder.mkdir()
        gpu = ['unix,gpu,utilization,memory_mib']
        for rank in range(8):
            sm.append(f'{start + 10},{rank},70')
            gpu += [f'{start - 10},{rank},0,1000', f'{start + 10},{rank},90,3000']
            # Rank 7 finishes last. The warmup is intentionally far slower than steady state.
            wall = duration if rank == 7 else duration - .01
            rows = []
            for step in range(1, 121):
                padding = 10 if step % 2 else 9
                rows.append(dict(step=step, optimizer_step=step, wall_s=40 if step <= 20 else wall,
                                 data_s=.01, model_s=wall - .01, valid_tokens=100 - padding, padded_tokens=padding,
                                 cot_tokens=15, mask_reuse=variant != 'A', mlp_unpad=variant == 'C' and padding >= 10,
                                 fingerprint=f'{rank}-{step}', action_loss=1., cot_loss=2.,
                                 total_loss=1.2, grad_norm=.1))
            trace = dict(variant=variant, rank=rank, world_size=8, global_batch=520, warmup=20, measured=100,
                         start_unix=start, end_unix=start + wall * 100, elapsed_s=wall * 100,
                         peak_allocated_gib=30 + rank, peak_reserved_gib=42, initial_digest=f'weights{rank}', steps=rows)
            (folder / f'rank{rank}.json').write_text(json.dumps(trace))
        (folder / 'gpu.csv').write_text('\n'.join(gpu) + '\n')
    (tmp_path / 'sm.csv').write_text('\n'.join(sm) + '\n')
    return tmp_path


def test_generate_report(trials):
    report.main(trials, trials / 'sm.csv')
    result = json.loads((trials / 'summary.json').read_text())
    a = result['variants']['A']
    assert not result['warnings']
    assert a['seconds_per_step'] == a['p95_s'] == a['p50_s'] == 2
    assert a['samples_per_second'] == 260
    assert a['peak_allocated_gib'] == 37
    assert a['gpu_util_pct'] == 90 and a['sm_active_pct'] == 70
    assert a['valid_tokens'] == 72400 and a['cot_tokens'] == 12000 and a['padding_pct'] == 9.5
    assert result['variants']['C']['mlp_unpad_pct'] == 50
    assert result['comparisons']['B/A']['gain_pct'] == pytest.approx(25)
    assert result['comparisons']['C/A']['speedup'] == pytest.approx(2 / 1.5)
    assert result['comparisons']['C/B']['faster_blocks'] == 10
    assert result['comparisons']['C/B']['median_gain_pct'] == pytest.approx(100 * (1.6 / 1.5 - 1))
    assert (trials / 'performance.png').read_bytes().startswith(b'\x89PNG')
    assert 'performance.png' in (trials / 'report.md').read_text()


def test_block_timing_uses_slowest_rank_after_summing_steps(trials):
    # Individual steps have different stragglers. The slowest complete ten-step block is still 20 s.
    for rank in (6, 7):
        path = trials / f'A/rank{rank}.json'
        trace = json.loads(path.read_text())
        for i, row in enumerate(trace['steps'][20:30]):
            row['wall_s'] += .5 if i % 2 == rank % 2 else -.5
            row['model_s'] = row['wall_s'] - row['data_s']
        path.write_text(json.dumps(trace))
    result = report.summarize(trials)
    a = result['variants']['A']
    assert a['block_seconds'][0] == pytest.approx(20.)
    assert a['p95_s'] > 2.4
    assert result['comparisons']['B/A']['block_gain_pct'][0] == pytest.approx(25.)


def test_missing_step_excludes_comparison(trials):
    path = trials / 'B/rank2.json'
    trace = json.loads(path.read_text())
    trace['steps'].pop()
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match='Incomplete trace'):
        report.summarize(trials)


def test_unavailable_or_partial_telemetry(trials):
    (trials / 'A/gpu.csv').unlink()
    (trials / 'B/gpu.csv').write_text('unix,gpu,utilization,memory_mib\n2002,0,75,1234\n')
    result = report.summarize(trials)
    assert result['variants']['A']['gpu_util_pct'] is None
    assert result['variants']['B']['gpu_util_pct'] is None
    assert result['variants']['C']['sm_active_pct'] is None
    assert len(result['warnings']) == 3


def test_cloudml_sm_collection(trials, monkeypatch):
    payload = {
        'resource': {'taskId': 't-test'}, 'metric': {'id': 'gpu-sm-active', 'unit': 'percent'},
        'limits': {'truncated': False},
        'series': [dict(points=[dict(ts=f'1970-01-01T08:{minute}:50+08:00', value=65 + i)
                              for minute in ('16', '33', '50')]) for i in range(8)],
    }

    def query(cmd, **kwargs):
        assert cmd[:4] == ['cml', 'metrics', 'query', 't-test']
        assert cmd[cmd.index('--from') + 1] == '1000'
        assert cmd[cmd.index('--to') + 1] == '3150'
        return json.dumps({'data': payload})

    monkeypatch.setattr(report.subprocess, 'check_output', query)
    path = report.collect_sm(trials, 't-test', 10076)
    result = report.summarize(trials, path)
    assert all(v['sm_active_pct'] == 68.5 for v in result['variants'].values())
    payload['limits']['truncated'] = True
    with pytest.raises(ValueError, match='complete SM'):
        report.collect_sm(trials, 't-test', 10076)


@pytest.mark.parametrize(('field', 'value', 'message'), [
    ('initial_digest', 'stale', 'Initial weights'),
    ('fingerprint', 'other-sample', 'Sample or token'),
    ('optimizer_step', 88, 'optimizer step'),
    ('grad_norm', float('nan'), 'grad_norm'),
    ('total_loss', 1.25, 'CoT weight'),
    ('mask_reuse', False, 'optimization path'),
    ('mlp_unpad', False, 'optimization path'),
])
def test_invalid_comparison(trials, field, value, message):
    path = trials / 'C/rank5.json'
    trace = json.loads(path.read_text())
    target = trace if field == 'initial_digest' else trace['steps'][20]
    target[field] = value
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match=message):
        report.summarize(trials)
