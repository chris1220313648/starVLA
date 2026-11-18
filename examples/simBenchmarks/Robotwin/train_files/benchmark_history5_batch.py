"""Measure eight-GPU history5 throughput and power at per-GPU batches of 16, 24 and 32."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def throughput(batch, start, end, first, last):
    if batch < 1 or end <= start or last <= first:
        raise ValueError('Invalid measurement window')
    return (last - first) * 8 * batch / (end - start)


def is_oom(text):
    return any(marker in text for marker in (
        'CUDA out of memory', 'torch.OutOfMemoryError', 'CUDA error: out of memory'))


def failure_kind(text):
    if is_oom(text):
        return 'oom'
    if 'FloatingPointError: Training produced a non-finite loss' in text:
        return 'nonfinite'
    return 'error'


def power_summary(rows, start, end):
    import numpy as np
    selected = [r for r in rows if start <= r['monotonic'] <= end]
    if len(selected) < 2:
        raise ValueError('Missing power samples in measurement window')
    times = np.array([r['monotonic'] for r in selected])
    values = np.array([r['power_w'] for r in selected])
    dt = np.diff(times)
    if dt.max() > 1.0 or times[0] - start > 1 or end - times[-1] > 1:
        raise ValueError('Power telemetry has a gap longer than one second')
    median = float(np.median(values))
    low = values < .7 * median
    low_seconds, longest, duration = 0., 0., 0.
    for i, delta in enumerate(dt):
        if low[i] and low[i + 1]:
            duration += float(delta)
        else:
            if duration >= 1:
                low_seconds += duration
                longest = max(longest, duration)
            duration = 0.
    if duration >= 1:
        low_seconds += duration
        longest = max(longest, duration)
    mean = float(np.sum((values[:-1] + values[1:]) / 2 * dt) / dt.sum())
    std = float(values.std())
    return dict(mean_w=mean, median_w=median, p5_w=float(np.percentile(values, 5)),
                p95_w=float(np.percentile(values, 95)), std_w=std, cv=std / mean,
                low_fraction=low_seconds / (end - start), longest_low_s=longest,
                samples=len(selected), max_gap_s=float(dt.max()))


def train_worker(config_path):
    import torch
    from omegaconf import OmegaConf
    from accelerate.utils import set_seed
    from starVLA.training import train_starvla as trainer

    cfg = trainer.apply_config_compat(OmegaConf.load(config_path))
    cfg.config_yaml = str(config_path)
    set_seed(cfg.seed)
    target_steps = int(cfg.trainer.max_train_steps)
    boundaries = (50, 190) if target_steps == 200 else (100, 490)
    original_log = trainer.VLATrainer._log_metrics

    def log_metrics(self, metrics):
        original_log(self, metrics)
        step = self.completed_steps
        if step in boundaries:
            torch.cuda.synchronize()
            self.accelerator.wait_for_everyone()
            torch.cuda.synchronize()
        if self.accelerator.is_main_process and (step % 10 == 0 or step in boundaries):
            with (Path(self.config.output_dir) / 'step_times.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=step, monotonic=time.monotonic(),
                                             wall_time=time.time())) + '\n')

    def finalize(self):
        # Short benchmarks retain metrics, not a 14 GB final checkpoint per trial.
        self.accelerator.wait_for_everyone()

    # Hooks are confined to this benchmark process; the production trainer is untouched.
    trainer.VLATrainer._log_metrics = log_metrics
    trainer.VLATrainer._finalize_training = finalize
    trainer.main(cfg, dedicated_process=True)


def sample_gpus(path, done, errors):
    import pynvml as nv
    fields = ['monotonic', 'wall_time', 'gpu', 'power_w', 'power_average_w',
              'power_sensor_timestamp_us', 'utilization', 'memory_mib', 'sm_mhz',
              'temperature_c']
    try:
        nv.nvmlInit()
        handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(8)]
        def read_gpu(gpu):
            handle = handles[gpu]
            power, average = nv.nvmlDeviceGetFieldValues(handle, [
                nv.NVML_FI_DEV_POWER_INSTANT, nv.NVML_FI_DEV_POWER_AVERAGE])
            if power.nvmlReturn != nv.NVML_SUCCESS or average.nvmlReturn != nv.NVML_SUCCESS:
                raise RuntimeError('GPU power is unavailable')
            return dict(gpu=gpu, power_w=power.value.uiVal / 1000,
                power_average_w=average.value.uiVal / 1000,
                power_sensor_timestamp_us=power.timestamp,
                utilization=nv.nvmlDeviceGetUtilizationRates(handle).gpu,
                memory_mib=nv.nvmlDeviceGetMemoryInfo(handle, version=nv.nvmlMemory_v2).used / 2**20,
                sm_mhz=nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM),
                temperature_c=nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU))
        deadline = time.monotonic()
        with path.open('w') as stream, ThreadPoolExecutor(max_workers=8) as pool:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            while not done.is_set():
                stamp, wall = time.monotonic(), time.time()
                for row in pool.map(read_gpu, range(8)):
                    writer.writerow(dict(monotonic=stamp, wall_time=wall, **row))
                stream.flush()
                deadline += .2
                done.wait(max(0, deadline - time.monotonic()))
    except Exception as error:
        errors.append(repr(error))
    finally:
        nv.nvmlShutdown()


def summarize_trial(run, batch, repeat, steps):
    marks = {r['step']: r for r in map(json.loads, (run / 'step_times.jsonl').read_text().splitlines())}
    first, last = (50, 190) if steps == 200 else (100, 490)
    start, end = marks[first]['monotonic'], marks[last]['monotonic']
    metrics = list(map(json.loads, (run / 'metrics.jsonl').read_text().splitlines()))
    if metrics[-1]['step'] != steps or any(not math.isfinite(r[k]) for r in metrics
            for k in ('total_loss', 'action_dit_loss', 'cot_loss', 'grad_norm')):
        raise ValueError('Training did not complete with finite metrics')
    if any(r['cot_samples'] <= 0 for r in metrics):
        raise ValueError('Missing CoT supervision')
    health = list(map(json.loads, (run / 'health.jsonl').read_text().splitlines()))
    if not health or any(r['stop'] for r in health):
        raise ValueError('Training health check failed')
    with (run / 'gpu.csv').open() as stream:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    per_gpu = {str(gpu): power_summary([r for r in rows if r['gpu'] == gpu], start, end)
               for gpu in range(8)}
    total_by_time = {}
    for row in rows:
        total_by_time[row['monotonic']] = total_by_time.get(row['monotonic'], 0.) + row['power_w']
    total = power_summary([dict(monotonic=t, power_w=p) for t, p in total_by_time.items()], start, end)
    speed = throughput(batch, start, end, first, last)
    measured = [r for r in metrics if first < r['step'] <= last]
    result = dict(status='ok', batch=batch, global_batch=8 * batch, repeat=repeat, steps=steps,
        run=str(run), start_monotonic=start, end_monotonic=end,
        measured_seconds=end-start, measured_samples=(last-first)*8*batch,
        samples_per_second=speed, seconds_per_step=(end-start)/(last-first),
        peak_memory_mib=max(r['memory_mib'] for r in rows),
        mean_data_s=statistics.mean(r['timing/data'] for r in measured),
        mean_model_s=statistics.mean(r['timing/model'] for r in measured),
        per_gpu_power=per_gpu, total_power=total, samples_per_joule=speed/total['mean_w'],
        power_stable=all(v['cv'] <= .1 and v['low_fraction'] < .01 for v in per_gpu.values()))
    write_json(run / 'result.json', result)
    return result


def ranking(results, candidates=None):
    if candidates is not None:
        results = [row for row in results if row['batch'] in candidates]
    groups = {}
    failed = {r['batch'] for r in results if r['status'] != 'ok'}
    for row in results:
        if row['status'] == 'ok' and row['batch'] not in failed:
            groups.setdefault(row['batch'], []).append(row)
    return sorted([dict(batch=b, trials=len(rows), samples_per_second=
        sum(r['measured_samples'] for r in rows)/sum(r['measured_seconds'] for r in rows))
        for b, rows in groups.items()], key=lambda r: r['samples_per_second'], reverse=True)


def run_benchmark(output, resume=False, batch_size=None):
    from omegaconf import OmegaConf
    import pynvml as nv
    from types import SimpleNamespace
    from examples.simBenchmarks.Robotwin.train_files import groundingpi_robotwin as runner

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'status.json').exists() and not resume:
        raise FileExistsError('Use a fresh benchmark output directory')
    shutil.copy2(__file__, output / ('benchmark_resumed.py' if resume else 'benchmark_script.py'))
    candidates = (batch_size,) if batch_size is not None else (16, 24, 32)
    state = dict(status='preparing', pid=os.getpid(), results=[], batch_candidates=candidates,
                 config='history5_stride40_causal',
                 gradient_accumulation_steps=1, gpus=list(range(8)))
    if resume:
        previous = json.loads((output / 'status.json').read_text())
        state['results'] = previous['results']
        known = {r['run'] for r in state['results']}
        for run in sorted(output.glob('batch_*_round_*')):
            if str(run) in known:
                continue
            kind = failure_kind((run / 'train.log').read_text(errors='replace'))
            if kind == 'error':
                raise RuntimeError(f'Cannot automatically resume unknown failure: {run}')
            parts = run.name.split('_')
            result = dict(status=kind, batch=int(parts[1]), repeat=int(parts[3]), run=str(run))
            write_json(run / 'result.json', result)
            state['results'].append(result)
    child = None

    def save(**values):
        state.update(values, updated_at=time.time())
        write_json(output / 'status.json', state)

    def stop_child():
        if child is None:
            return
        try:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        except ProcessLookupError:
            pass

    def cancel(signum, frame):
        raise InterruptedError(signum)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, cancel)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7', WANDB_MODE='disabled',
        TOKENIZERS_PARALLELISM='false', NO_ALBUMENTATIONS_UPDATE='1', OMP_NUM_THREADS='4',
        MAX_JOBS='4', TORCHDYNAMO_DISABLE='1', PYTHONUNBUFFERED='1',
        PYTHONPATH=str(ROOT)+os.pathsep+os.environ.get('PYTHONPATH', ''))
    env.pop('STARVLA_DISABLE_DEEPSPEED', None)
    import torch
    env['CUDA_HOME'] = '/usr/local/cuda-' + torch.version.cuda
    nv.nvmlInit()
    handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(8)]
    write_json(output / 'gpu_info.json', [dict(index=i, name=nv.nvmlDeviceGetName(h),
        total_mib=nv.nvmlDeviceGetMemoryInfo(h, version=nv.nvmlMemory_v2).total/2**20,
        power_limit_w=nv.nvmlDeviceGetPowerManagementLimit(h)/1000) for i,h in enumerate(handles)])
    (output / 'git_revision.txt').write_text(subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT))
    (output / 'source_changes.patch').write_text(subprocess.check_output(['git','diff','--binary'],text=True,cwd=ROOT))

    def trial(batch, repeat=1, steps=200):
        nonlocal child
        existing = next((r for r in state['results'] if r['batch']==batch and r['repeat']==repeat),None)
        if existing is not None:
            return existing
        for _ in range(12):
            if all(not nv.nvmlDeviceGetComputeRunningProcesses(h) and
                   nv.nvmlDeviceGetMemoryInfo(h, version=nv.nvmlMemory_v2).used < 128*2**20 for h in handles):
                break
            time.sleep(5)
        else:
            raise RuntimeError('GPUs occupied; refusing to overlap trials')
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 29873))
        run = output / f'batch_{batch}_round_{repeat}'
        args = SimpleNamespace(framework='pi05_eef',
            config_yaml=HERE/'groundingpipi05_eef_history5_stride40_causal.yaml',
            dataset_root=Path('/share/project/robot-rfm/robot-processed-data/lerobot_v3_data/robotwin2.0_EEF20_RGB_Lerobotv3'),
            data_root=ROOT/'playground/Datasets/robotwin_eef20_rgb_lerobot_cot_canvas_seen100_v1',
            raw_data=Path('/share/project/robot-rfm/robot-raw-data/RoboTwin2.0/dataset'),
            cot_root=Path('/share/project/robot-rfm/robot-processed-data/lerobot_v3_data/robotwin2.0_Lerobotv3_cot/clean/20261029_v1'),
            model=ROOT/'playground/Pretrained_models/GroundingPI', output=run,
            with_cot=True, cot_loss_weight=.1, image_input_mode='composite', instruction_source='seen',
            color_jitter=.2, filter_static_segments=True, batch_size=batch, workers=8,
            gradient_accumulation_steps=1, steps=steps, gpus=8, train_port=29873,
            image_size=224, num_warmup_steps=500, health_check_interval=100,
            save_interval=1000000000, dry_run=True)
        runner.train(args)
        cfg = OmegaConf.load(run/'launch.yaml')
        assert cfg.framework.vlm_attention_mode == 'causal'
        assert cfg.framework.cot_training_mode == 'history_canvas_v1'
        assert cfg.framework.qwenvl.attn_implementation == 'flash_attention_2'
        assert cfg.datasets.vla_data.history_frames == 4 and cfg.datasets.vla_data.history_stride == 40
        command = [sys.executable, '-m', 'accelerate.commands.launch', '--config_file', str(run/'accelerate.yaml'),
            '--num_processes', '8', '--main_process_port', '29873', str(Path(__file__).resolve()),
            '--train-worker', str(run/'launch.yaml')]
        write_json(run/'command.json', dict(command=command, cwd=str(ROOT), env={
            k: env[k] for k in ('CUDA_VISIBLE_DEVICES', 'WANDB_MODE', 'TOKENIZERS_PARALLELISM',
                'NO_ALBUMENTATIONS_UPDATE', 'OMP_NUM_THREADS', 'MAX_JOBS',
                'TORCHDYNAMO_DISABLE', 'PYTHONUNBUFFERED', 'PYTHONPATH', 'CUDA_HOME',
                'GLOO_SOCKET_IFNAME', 'NCCL_SOCKET_IFNAME', 'NCCL_IB_HCA') if k in env},
            rlimit_nofile=resource.getrlimit(resource.RLIMIT_NOFILE)))
        save(status='running', batch=batch, repeat=repeat, current_run=str(run))
        print(f'Starting batch={batch}, repeat={repeat}, steps={steps}', flush=True)
        done, errors = threading.Event(), []
        sampler = threading.Thread(target=sample_gpus, args=(run/'gpu.csv', done, errors), daemon=True)
        sampler.start()
        try:
            with (run/'train.log').open('w') as log:
                child = subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL,start_new_session=True)
                save(trial_pid=child.pid)
                started = time.monotonic()
                while child.poll() is None:
                    if errors:
                        raise RuntimeError('Telemetry failed: '+str(errors))
                    if time.monotonic()-started > 4*3600:
                        raise TimeoutError('Trial exceeded four hours')
                    time.sleep(1)
                code = child.returncode
        finally:
            stop_child()
            child = None
            done.set()
            sampler.join(timeout=10)
        if errors:
            raise RuntimeError('Telemetry failed: '+str(errors))
        if code:
            kind = failure_kind((run/'train.log').read_text(errors='replace'))
            if kind == 'error':
                raise RuntimeError(f'Unclassified training failure: {run}')
            result = dict(status=kind,batch=batch,repeat=repeat,run=str(run))
            write_json(run/'result.json', result)
        else:
            result = summarize_trial(run,batch,repeat,steps)
        state['results'].append(result)
        save(ranking=ranking(state['results'], candidates))
        print('RESULT '+json.dumps({k:result[k] for k in ('status','batch','repeat','samples_per_second','power_stable') if k in result}),flush=True)
        return result

    try:
        save()
        if batch_size is not None:
            result = trial(batch_size)
            save(status='complete' if result['status'] == 'ok' else 'failed',
                 single_batch=batch_size, benchmark_complete=result['status'] == 'ok')
            return
        for batch in candidates:
            if trial(batch)['status'] == 'oom':
                break
        while True:
            eligible = ranking(state['results'], candidates)
            confirmed = eligible[:2]
            if not confirmed:
                raise RuntimeError('No stable candidates remain')
            pending = [(r['batch'], repeat, 200) for repeat in (2,3) for r in
                (confirmed if repeat==2 else list(reversed(confirmed)))
                if not any(x['batch']==r['batch'] and x['repeat']==repeat for x in state['results'])]
            if not pending and len(confirmed)==2 and confirmed[0]['samples_per_second']/confirmed[1]['samples_per_second'] < 1.03:
                pending = [(r['batch'],4,500) for r in confirmed if not any(
                    x['batch']==r['batch'] and x.get('steps')==500 for x in state['results'])]
            if not pending:
                break
            for batch, repeat, steps in pending:
                if trial(batch,repeat,steps)['status'] != 'ok':
                    break
        first_failure = min((row for row in state['results'] if row['batch'] in candidates and row['status'] != 'ok'),
                            key=lambda row: row['batch'], default={})
        save(status='complete',confirmed_ranking=confirmed,selected_batch=confirmed[0]['batch'],
             max_validated_batch=max(row['batch'] for row in eligible),
             first_failing_batch=first_failure.get('batch'), first_failure_kind=first_failure.get('status'),
             near_tie=len(confirmed)==2 and confirmed[0]['samples_per_second']/confirmed[1]['samples_per_second'] < 1.03)
    except BaseException as error:
        stop_child()
        save(status='failed',error=repr(error))
        raise
    finally:
        nv.nvmlShutdown()


def self_test():
    assert throughput(4,10,30,50,190)==224
    assert is_oom('torch.OutOfMemoryError: CUDA out of memory')
    assert not is_oom('RuntimeError: invalid image')
    assert failure_kind('FloatingPointError: Training produced a non-finite loss') == 'nonfinite'
    assert ranking([dict(batch=48,status='nonfinite')]) == []
    past = [dict(batch=b, status='ok', measured_samples=b, measured_seconds=1) for b in (16, 20, 24)]
    assert [r['batch'] for r in ranking(past, (16, 24, 32))] == [24, 16]
    rows=[dict(monotonic=i/5,power_w=400.) for i in range(51)]
    assert power_summary(rows,0,10)['cv']==0
    for row in rows[10:21]:
        row['power_w']=100.
    assert power_summary(rows,0,10)['longest_low_s'] >= 1.99
    try:
        power_summary([],0,10)
    except ValueError:
        pass
    else:
        raise AssertionError('Missing telemetry must fail')
    print('PASS: throughput, OOM classification, stable power, sustained dips, missing telemetry')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--train-worker',type=Path)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--batch-size',type=int,
                        help='Run only this per-GPU batch for one 200-step trial')
    args=parser.parse_args()
    if args.batch_size is not None and (args.batch_size < 1 or args.resume):
        parser.error('--batch-size must be positive and cannot be combined with --resume')
    if args.self_test:
        self_test()
    elif args.train_worker:
        train_worker(args.train_worker)
    elif args.output:
        run_benchmark(args.output,args.resume,args.batch_size)
    else:
        parser.error('--output is required')
