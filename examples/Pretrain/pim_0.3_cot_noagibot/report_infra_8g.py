"""Validate and compare the three PIM CoT trials on CPU using saved rank traces."""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess

import numpy as np

WORLD, BATCH, WARMUP, MEASURED, BLOCK = 8, 520, 20, 100, 10
TRIALS = {'A': '原始 CoT', 'B': '复用 mask', 'C': '复用 mask 并跳过 MLP 填充位置'}
PAIRS = ('B/A', 'C/B', 'C/A')


def collect_sm(root, job, workspace):
    """Run on the authenticated client after training. No credentials are copied to the job."""
    bounds = [json.loads((root / variant / f'rank{i}.json').read_text())
              for variant in TRIALS for i in range(WORLD)]
    start = math.floor(min(x['start_unix'] for x in bounds))
    end = math.ceil(max(x['end_unix'] for x in bounds))
    command = ['cml', 'metrics', 'query', job, '--workspace-id', str(workspace),
               '--metric', 'gpu-sm-active', '--from', str(start), '--to', str(end), '--step', '30s', '-o', 'json']
    payload = json.loads(subprocess.check_output(command, text=True, timeout=90))['data']
    if (payload['resource']['taskId'] != job or payload['metric']['id'] != 'gpu-sm-active'
            or payload['metric']['unit'] != 'percent' or payload['limits']['truncated']
            or len(payload['series']) != WORLD):
        raise ValueError('Expected eight complete SM activity series for the requested job')
    # CloudML can return the same pod label for all GPUs. The index identifies a series,
    # not a training rank. Only aggregate the series with equal weight.
    path = root / 'sm.csv'
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('unix', 'gpu', 'sm_active'))
        for gpu, series in enumerate(payload['series']):
            for point in series['points']:
                ts = datetime.fromisoformat(point['ts'].replace('Z', '+00:00')).timestamp()
                writer.writerow((ts, gpu, point['value']))
    tmp.replace(path)
    return path


def read_rank(path, variant, rank, baseline):
    trace = json.loads(path.read_text())
    expected = dict(variant=variant, rank=rank, world_size=WORLD, global_batch=BATCH, warmup=WARMUP, measured=MEASURED)
    for field, value in expected.items():
        if trace.get(field) != value:
            raise ValueError(f'{path} expected {field}={value}')
    if not trace.get('initial_digest') or len(trace['steps']) != WARMUP + MEASURED:
        raise ValueError(f'Incomplete trace at {path}')
    if baseline and trace['initial_digest'] != baseline['initial_digest']:
        raise ValueError(f'Initial weights differ from A at {path}')
    for field in ('start_unix', 'end_unix', 'elapsed_s', 'peak_allocated_gib', 'peak_reserved_gib'):
        if not math.isfinite(trace[field]) or trace[field] <= 0:
            raise ValueError(f'Invalid {field} at {path}')
    for i, row in enumerate(trace['steps'], 1):
        where = f'{path} step {i}'
        if row['step'] != i or row['optimizer_step'] != i:
            raise ValueError(f'Unexpected optimizer step at {where}')
        for field in ('wall_s', 'data_s', 'model_s', 'action_loss', 'cot_loss', 'total_loss', 'grad_norm'):
            if not math.isfinite(row[field]) or row[field] < 0:
                raise ValueError(f'Invalid {field} at {where}')
        if row['wall_s'] <= 0 or row['model_s'] <= 0:
            raise ValueError(f'Invalid timing at {where}')
        if not math.isclose(row['total_loss'], row['action_loss'] + 0.1 * row['cot_loss'], rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError(f'Incorrect CoT weight at {where}')
        valid, padded = row['valid_tokens'], row['padded_tokens']
        if valid <= 0 or padded < 0 or not 0 <= row['cot_tokens'] <= valid:
            raise ValueError(f'Invalid token counts at {where}')
        expect_unpad = variant == 'C' and 10 * padded >= valid + padded
        if row['mask_reuse'] != (variant != 'A') or row['mlp_unpad'] != expect_unpad:
            raise ValueError(f'Unexpected optimization path at {where}')
        fields = ('fingerprint', 'valid_tokens', 'padded_tokens', 'cot_tokens')
        if not row['fingerprint'] or (baseline and any(row[k] != baseline['steps'][i - 1][k] for k in fields)):
            raise ValueError(f'Sample or token mismatch at {where}')
    return trace


def telemetry(path, field, start, end, warnings, label):
    """Give each GPU equal weight. Missing optional monitoring cannot invalidate training timings."""
    if path is None:
        return None
    values = [[] for _ in range(WORLD)]
    try:
        with path.open(newline='') as stream:
            for row in csv.DictReader(stream):
                if start <= float(row['unix']) <= end:
                    gpu, value = int(row['gpu']), float(row[field])
                    if not 0 <= gpu < WORLD or not 0 <= value <= 100:
                        raise ValueError('invalid telemetry sample')
                    values[gpu].append(value)
    except (OSError, KeyError, ValueError, TypeError, csv.Error):
        warnings.append(f'{label} 监控缺失或格式异常。')
        return None
    if not all(values):
        warnings.append(f'{label} 计时窗口内只有 {sum(map(bool, values))} 张卡有读数。')
        return None
    return float(np.mean([np.mean(samples) for samples in values]))


def summarize(root, sm_file=None):
    variants, warnings = {}, []
    if sm_file is None:
        warnings.append('未提供 SM 活跃度数据，可用 --sm-file 补充。')
    baseline = [None] * WORLD
    for name in TRIALS:
        folder = root / name
        traces = [read_rank(folder / f'rank{i}.json', name, i, baseline[i]) for i in range(WORLD)]
        if name == 'A':
            baseline = traces
        start = max(r['start_unix'] for r in traces)
        end = min(r['end_unix'] for r in traces)
        if start >= end:
            raise ValueError(f'No common timing window across ranks in {name}')
        elapsed = max(r['elapsed_s'] for r in traces)
        measured = [r['steps'][WARMUP:] for r in traces]
        rows = [step for part in measured for step in part]
        wall = np.array([[step['wall_s'] for step in part] for part in measured])
        # A slow rank can change between steps. Take the maximum *after* summing each block.
        blocks = wall.reshape(WORLD, -1, BLOCK).sum(axis=2).max(axis=0)
        slowest = wall.max(axis=0)
        valid = sum(r['valid_tokens'] for r in rows)
        padded = sum(r['padded_tokens'] for r in rows)
        variants[name] = dict(
            start_unix=start, end_unix=end, elapsed_s=elapsed,
            seconds_per_step=elapsed / MEASURED, samples_per_second=BATCH * MEASURED / elapsed,
            p50_s=float(np.percentile(slowest, 50)), p95_s=float(np.percentile(slowest, 95)),
            max_rank_wall_s=slowest.tolist(), block_seconds=blocks.tolist(),
            peak_allocated_gib=max(r['peak_allocated_gib'] for r in traces),
            peak_reserved_gib=max(r['peak_reserved_gib'] for r in traces),
            valid_tokens=valid, padded_tokens=padded, cot_tokens=sum(r['cot_tokens'] for r in rows),
            valid_tokens_per_second=valid / elapsed, padding_pct=100 * padded / (valid + padded),
            mask_reuse_pct=100 * sum(r['mask_reuse'] for r in rows) / len(rows),
            mlp_unpad_pct=100 * sum(r['mlp_unpad'] for r in rows) / len(rows),
            gpu_util_pct=telemetry(folder / 'gpu.csv', 'utilization', start, end, warnings, f'{name} 组 GPU'),
            sm_active_pct=telemetry(sm_file, 'sm_active', start, end, warnings, f'{name} 组 SM'),
        )
    if not variants['C']['mlp_unpad_pct']:
        warnings.append('C 组没有批次达到 10% 填充阈值，未测到跳过填充位置的收益。')

    comparisons = {}
    for pair in PAIRS:
        new, old = [variants[k] for k in pair.split('/')]
        speedup = new['samples_per_second'] / old['samples_per_second']
        gains = 100 * (np.array(old['block_seconds']) / new['block_seconds'] - 1)
        comparisons[pair] = dict(speedup=speedup, gain_pct=100 * (speedup - 1), block_gain_pct=gains.tolist(),
                                 faster_blocks=int((gains > 0).sum()), median_gain_pct=float(np.median(gains)))
    return dict(world_size=WORLD, global_batch=BATCH, warmup=WARMUP, measured=MEASURED, block_size=BLOCK,
                variants=variants, comparisons=comparisons, warnings=warnings)


def plot(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    variants, comparisons = summary['variants'], summary['comparisons']
    colors = ['#395575', '#087e79', '#cc651f']
    fig = plt.figure(figsize=(12, 7), layout='constrained')
    bars, gains, timing = fig.subplot_mosaic([['bars', 'gains'], ['timing', 'timing']]).values()
    speeds = [v['samples_per_second'] for v in variants.values()]
    bars.bar_label(bars.bar(['A   Baseline', 'B   Mask reuse', 'C   + MLP unpad'], speeds, color=colors, width=.58),
                   fmt='%.2f', padding=4)
    bars.set(ylim=(0, max(speeds) * 1.2), title='Throughput (samples/s)')
    for (pair, item), color in zip(comparisons.items(), colors, strict=True):
        gains.plot(range(1, MEASURED // BLOCK + 1), item['block_gain_pct'], marker='.', label=pair, color=color)
    gains.axhline(0, color='#556577', lw=.8, ls='--')
    gains.set(title=f'Paired throughput gain (%) by {BLOCK}-step block', xticks=range(1, MEASURED // BLOCK + 1))
    for (name, item), color in zip(variants.items(), colors, strict=True):
        timing.plot(range(WARMUP + 1, WARMUP + MEASURED + 1), item['max_rank_wall_s'], label=name, color=color)
    timing.set(title='Slowest rank per step (s)', xlabel='Optimizer step')
    for ax in (bars, gains, timing):
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
        if ax is not bars:
            ax.legend(ncol=3, frameon=False)
    fig.suptitle(f'PIM 0.3 CoT    /    {WORLD} GPUs × {BATCH // WORLD} samples    /    '
                 f'{WARMUP} warmup + {MEASURED} timed steps', weight='bold')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def markdown(summary):
    def percent(value):
        return '—' if value is None else f'{value:.2f}%'

    variants = summary['variants']
    lines = ['# PIM 0.3 CoT 单机 8 卡对照', '',
             f'每卡 {BATCH // WORLD} 条样本。每组预热 {WARMUP} 步后，计时 {MEASURED} 步，覆盖 {BATCH * MEASURED:,} 条样本。'
             '按相同进程编号核对，三组的初始权重摘要、逐步样本指纹和 token 数一致。', '',
             '| 组别 | 样本/秒 | 秒/步 | P50 秒 | P95 秒 | GPU 利用率 | SM 活跃度 | 峰值分配 GiB | 峰值预留 GiB |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, r in variants.items():
        lines.append(f"| {name} {TRIALS[name]} | {r['samples_per_second']:.2f} | {r['seconds_per_step']:.3f} | "
                     f"{r['p50_s']:.3f} | {r['p95_s']:.3f} | "
                     f"{percent(r['gpu_util_pct'])} | {percent(r['sm_active_pct'])} | "
                     f"{r['peak_allocated_gib']:.2f} | {r['peak_reserved_gib']:.2f} |")
    lines += ['', '| 吞吐对比 | 总体增幅 | 配对分段增幅中位数 | 提速分段数 |', '|---|---:|---:|---:|']
    for pair, c in summary['comparisons'].items():
        lines.append(f"| {pair} | {c['gain_pct']:+.2f}% | {c['median_gain_pct']:+.2f}% | "
                     f"{c['faster_blocks']} / {MEASURED // BLOCK} |")
    a = variants['A']
    lines += ['', f"每组计时阶段包含 {a['valid_tokens']:,} 个有效 token，其中 {a['cot_tokens']:,} 个用于 CoT 监督。"
              f"填充占比 {a['padding_pct']:.2f}%。B、C 两组全程复用 mask。"
              f"C 组在 {variants['C']['mlp_unpad_pct']:.2f}% 的单卡批次中跳过了 MLP 填充位置。", '',
              '![三组吞吐、分段增幅和逐步耗时](performance.png)', '',
              '总吞吐按八卡同步计时窗口中最长的耗时计算。P50 和 P95 取每步八卡最大耗时的分位数。'
              f'每 {BLOCK} 步按各卡区间耗时之和的最大值做配对比较。监控数据取计时窗口交集，各卡等权。'
              '每组只测一轮，分段波动反映同轮稳定性，结果仅适用于本次单机测试。']
    if summary['warnings']:
        lines.append('')
    lines.extend(f'- {warning}' for warning in summary['warnings'])
    return '\n'.join(lines) + '\n'


def main(root, sm_file=None):
    summary = summarize(root, sm_file)
    (root / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    plot(summary, root / 'performance.png')
    report = markdown(summary)
    (root / 'report.md').write_text(report)
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--sm-file', type=Path, help='CSV with unix, gpu (0–7), sm_active (percent)')
    source.add_argument('--cloudml-job', help='Query SM data using the local authenticated cml CLI')
    parser.add_argument('--workspace-id', type=int, default=10076)
    args = parser.parse_args()
    if args.cloudml_job:
        args.sm_file = collect_sm(args.root, args.cloudml_job, args.workspace_id)
    main(args.root, args.sm_file)
