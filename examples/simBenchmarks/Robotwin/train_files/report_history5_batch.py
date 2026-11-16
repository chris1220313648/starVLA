"""Render the saved batch benchmark evidence without rerunning training."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main(output):
    output = output.resolve()
    state = json.loads((output / 'status.json').read_text())
    results = state['results']
    good = [r for r in results if r['status'] == 'ok']
    failed_batches = {r['batch'] for r in results if r['status'] != 'ok'}
    if not good:
        raise ValueError('No completed successful trials')
    groups = {}
    for result in good:
        groups.setdefault(result['batch'], []).append(result)
    batches = sorted(groups)
    speeds = [sum(r['measured_samples'] for r in groups[b]) /
              sum(r['measured_seconds'] for r in groups[b]) for b in batches]
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    positions = np.arange(len(batches))
    ax.bar(positions, speeds, color=['#999999' if b in failed_batches else '#3569a8'
                                    for b in batches], width=.65)
    for x, b, speed in zip(positions, batches, speeds):
        ax.scatter([x]*len(groups[b]), [r['samples_per_second'] for r in groups[b]],
                   color='#222222', s=18, zorder=3)
        ax.annotate(f'{speed:.2f}', (x, speed), xytext=(0, 6), textcoords='offset points', ha='center')
    ax.set(xticks=positions, xticklabels=batches, xlabel='Batch per GPU (8 GPUs, accumulation = 1)',
           ylabel='Training samples / second', title='History5 / stride40 / causal: measured throughput')
    ax.set_ylim(0, max(speeds)*1.17)
    ax.grid(axis='y', alpha=.2)
    if failed_batches.intersection(batches):
        ax.text(.01, .98, 'Gray: excluded after a failed repeat', transform=ax.transAxes, va='top')
    fig.savefig(output/'throughput.png', dpi=160)
    plt.close(fig)

    diagnostics = []
    for result in good:
        run = Path(result['run'])
        with (run/'gpu.csv').open() as stream:
            rows = [{k:float(v) for k,v in row.items()} for row in csv.DictReader(stream)]
        start, end = result['start_monotonic'], result['end_monotonic']
        marks = [json.loads(line) for line in (run/'step_times.jsonl').read_text().splitlines()]
        origin = marks[0]['monotonic']
        fig, axes = plt.subplots(4,2,figsize=(13,9),sharex=True,sharey=True,constrained_layout=True)
        gpu_stats=[]
        total={}
        by_time={}
        for row in rows:
            total[row['monotonic']] = total.get(row['monotonic'],0)+row['power_w']
            if start <= row['monotonic'] <= end:
                by_time.setdefault(row['monotonic'],[]).append(row)
        for gpu, ax in enumerate(axes.flat):
            subset = [r for r in rows if r['gpu']==gpu and r['monotonic']>=origin]
            steady = [r for r in subset if start<=r['monotonic']<=end]
            ax.plot([r['monotonic']-origin for r in subset], [r['power_w'] for r in subset],
                    linewidth=.65,color='#3569a8',label='Instant power')
            ax.plot([r['monotonic']-origin for r in subset], [r['power_average_w'] for r in subset],
                    linewidth=.8,color='#d17d20',alpha=.85,label='NVML average')
            ax.axvspan(start-origin,end-origin,color='#398a46',alpha=.08)
            p=result['per_gpu_power'][str(gpu)]
            ax.set_title(f"GPU {gpu}: {p['mean_w']:.0f} W, CV {100*p['cv']:.1f}%")
            ax.set_ylim(0,750)
            ax.grid(alpha=.15)
            gpu_stats.append(dict(gpu=gpu,mean_utilization=float(np.mean([r['utilization'] for r in steady])),
                p5_utilization=float(np.percentile([r['utilization'] for r in steady],5)),
                min_sm_mhz=min(r['sm_mhz'] for r in steady),max_sm_mhz=max(r['sm_mhz'] for r in steady),
                max_temperature_c=max(r['temperature_c'] for r in steady)))
        axes[0,0].legend(loc='lower left',fontsize=8)
        fig.supxlabel('Seconds since completed step 10; green interval = throughput measurement')
        fig.supylabel('Power (W)')
        fig.suptitle(f"Batch {result['batch']}/GPU, round {result['repeat']}: per-GPU power")
        fig.savefig(run/'power_per_gpu.png',dpi=140)
        plt.close(fig)
        timeline=sorted(t for t in total if t>=origin)
        fig, axes=plt.subplots(2,1,figsize=(12,6),sharex=True,constrained_layout=True)
        axes[0].plot([t-origin for t in timeline],[total[t] for t in timeline],linewidth=.7)
        axes[0].set(ylabel='Total power (W)',ylim=(0,6000),title='Eight-GPU total power')
        intervals=[(b['monotonic']-origin, (b['monotonic']-a['monotonic'])/(b['step']-a['step']))
                   for a,b in zip(marks,marks[1:])]
        axes[1].plot([x for x,y in intervals],[y for x,y in intervals],marker='.',linewidth=.8)
        axes[1].set(ylabel='Wall seconds / step',xlabel='Seconds since completed step 10',ylim=(0,None))
        for ax in axes:
            ax.axvspan(start-origin,end-origin,color='#398a46',alpha=.08)
            ax.grid(alpha=.2)
        fig.savefig(run/'power_total.png',dpi=160)
        plt.close(fig)
        zoom_start=max(start,end-60)
        zoom_times=sorted(t for t in by_time if zoom_start<=t<=end)
        fig, axes=plt.subplots(2,1,figsize=(12,5.5),sharex=True,constrained_layout=True)
        axes[0].plot([t-zoom_start for t in zoom_times],[total[t] for t in zoom_times],linewidth=1)
        axes[0].set(ylabel='Eight-GPU power (W)',ylim=(0,6000),
                    title=f"Batch {result['batch']}, round {result['repeat']}: final 60 measured seconds")
        axes[1].plot([t-zoom_start for t in zoom_times],
                     [np.mean([r['utilization'] for r in by_time[t]]) for t in zoom_times],linewidth=1)
        axes[1].set(ylabel='Mean GPU utilization (%)',ylim=(0,105),xlabel='Seconds')
        for ax in axes:
            ax.grid(alpha=.2)
        fig.savefig(run/'power_zoom.png',dpi=160)
        plt.close(fig)
        simultaneous=sum(sum(r['power_w'] < .7*result['per_gpu_power'][str(int(r['gpu']))]['median_w']
                             for r in group)>=6 for group in by_time.values())/len(by_time)
        diagnostics.append(dict(batch=result['batch'],repeat=result['repeat'],gpus=gpu_stats,
                                six_or_more_gpus_low_fraction=simultaneous))
    (output/'power_diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')

    columns=['batch','global_batch','repeat','status','samples_per_second','seconds_per_step',
             'peak_memory_mib','mean_data_s','mean_model_s','samples_per_joule','power_stable']
    with (output/'summary.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    lines=['# History5 stride40 causal batch benchmark','',f"State: {state['status']}",'',
        '8 × H100 80 GB; gradient accumulation 1; workers 8/GPU; five images per training sample.',
        'Same pretrained weights and seed 42; RGB augmentation 0.2 and static filtering enabled.',
        'Short trials: steps 50–190; long confirmation: steps 100–490. Throughput uses synchronized wall-clock boundaries.',
        'First 500 optimizer steps use the same warmup schedule. Checkpoints are not saved in these benchmark runs.','',
        '| Batch/GPU | Global batch | Round | Samples/s | Seconds/step | Peak GPU GiB | Total W | Worst GPU power CV | Power stable |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|:---:|']
    for r in results:
        if r['status']!='ok':
            lines.append(f"| {r['batch']} | {r['batch']*8} | {r['repeat']} | {r['status'].upper()} | — | — | — | — | — |")
            continue
        worst=max(v['cv'] for v in r['per_gpu_power'].values())
        lines.append(f"| {r['batch']} | {r['global_batch']} | {r['repeat']} | {r['samples_per_second']:.3f} | "
            f"{r['seconds_per_step']:.3f} | {r['peak_memory_mib']/1024:.2f} | {r['total_power']['mean_w']:.0f} | "
            f"{worst:.1%} | {r['power_stable']} |")
    if 'selected_batch' in state:
        lines += ['',f"Selected batch/GPU: **{state['selected_batch']}**; near tie (<3%): {state['near_tie']}.",
            'Ranking combines measured samples / measured seconds over confirmation trials.']
    if state['status'] == 'stopped_by_user':
        interrupted = state['interrupted_trial']
        lines += ['', f"Stopped at user request during batch {interrupted['batch']}, after {interrupted['completed_steps']} completed steps.",
            f"Highest throughput among completed trials: batch/GPU **{state['best_completed_batch']}**.",
            'Each successful batch has one 200-step trial. Repeated trials and 500-step confirmation were not performed.',
            'The interrupted trial is excluded. Small throughput differences have not been confirmed by repeat measurements.']
    lines += ['', '## Aggregate throughput', '',
        '| Batch/GPU | Successful runs | Measured samples | Measured seconds | Samples/s | Trial range | Eligible |',
        '|---:|---:|---:|---:|---:|:---:|:---:|']
    for b, speed in zip(batches, speeds):
        trials = groups[b]
        trial_speeds = [r['samples_per_second'] for r in trials]
        lines.append(f"| {b} | {len(trials)} | {sum(r['measured_samples'] for r in trials)} | "
            f"{sum(r['measured_seconds'] for r in trials):.3f} | {speed:.3f} | "
            f"{min(trial_speeds):.3f}–{max(trial_speeds):.3f} | {b not in failed_batches} |")
    lines += ['', 'Any batch with a failed trial is excluded from selection, even if another trial succeeded.',
        'Non-finite loss is a numerical failure, not evidence of a GPU memory limit. The recommendation covers tested candidates only.',
        'Repeated runs use the same seed to measure throughput reproducibility; they do not establish stability across seeds.']
    lines += ['', 'Power stability: each GPU CV ≤10%, and sustained low-power dips occupy <1% of the measured window.',
        'A dip is power below 70% of that GPU median lasting at least one second. These thresholds describe the run, not hardware health.',
        'Instantaneous NVML power and averaged power are sampled every 200 ms. Actual sensor update timestamps are retained.',
        'Power and samples/J cover the eight GPUs only, excluding CPU and other system power.',
        'High-frequency throttle-reason polling was omitted because it disrupted the 200 ms power cadence; clocks and temperatures are retained.',
        'Peak memory includes initialization and all steps. A short test does not guarantee long-run memory headroom.',
        'Only throughput and power were measured; convergence and downstream success were not evaluated.','',
        '![Throughput](throughput.png)']
    for b in batches:
        r=groups[b][-1]
        relative=Path(r['run']).relative_to(output)
        lines += ['',f'## Batch {b}, round {r["repeat"]}',f'![Per-GPU power]({relative}/power_per_gpu.png)',
                  f'![Total power]({relative}/power_total.png)',
                  f'![Power detail]({relative}/power_zoom.png)']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(output/'REPORT.md')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    main(parser.parse_args().output)
