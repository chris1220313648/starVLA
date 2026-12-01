"""Exercise the cached launcher and shared-replica history without GPU jobs."""
import importlib
import json
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from examples.simBenchmarks.Robotwin.eval_files import evaluate_groundingpi_cached as evaluator


@pytest.fixture
def runtime(monkeypatch):
    if not (evaluator.KIT / 'examples/groundingpi/policy.py').exists():
        pytest.skip('Requires the adjacent RoboScope-Kit GroundingPI checkout')
    monkeypatch.syspath_prepend(str(evaluator.KIT / 'packages/roboscope-kit/src'))
    monkeypatch.syspath_prepend(str(evaluator.KIT / 'examples/groundingpi'))
    monkeypatch.setenv('STARVLA_ROOT', str(evaluator.ROOT))
    return importlib.import_module('evaluate_local')


@pytest.fixture
def launch(tmp_path, monkeypatch, runtime):
    from roboscope_kit.runtime.benchmark.cli import parse_args
    from roboscope_kit.runtime.benchmarks.robotwin.adapter import ROBOTWIN_ALL_TASKS

    cache = tmp_path / 'cache'
    hashes = {}
    entries = [{'seed': i, 'episode_info': {'info': {}}} for i in range(20)]
    for suite in evaluator.SUITES:
        for task in ROBOTWIN_ALL_TASKS:
            path = cache / 'seed-cache' / suite / f'{task}.pkl'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pickle.dumps(entries))
            hashes[str(path.relative_to(cache))] = evaluator.digest(path)
    runtime.write_json(cache / 'seed-hashes.json', hashes)
    runtime.write_json(cache / 'provenance.json', {'revisions': {'robotwin': 'test-revision'}})
    runtime.write_json(cache / 'manifest.json', {'runtime': {}, 'defaults': {}})
    checkpoint = tmp_path / 'model.pt'
    checkpoint.write_bytes(b'test checkpoint')
    monkeypatch.setattr(runtime, 'revision', lambda path: 'test-revision')
    monkeypatch.setattr(runtime, 'stop_job_children', lambda marker: None)
    monkeypatch.setattr(evaluator.subprocess, 'check_output', lambda *a, **kw: '')

    def invoke(options, failure=None):
        calls = []
        output = tmp_path / 'evaluation'

        def run(command, log, env, cwd, timeout):
            args = parse_args(command[3:])
            calls.append((args, env['CUDA_VISIBLE_DEVICES']))
            automatic = not args.quick_test and args.concurrency is None
            selection = ({'k': 6 if args.suite == 'demo_clean' else 4, 'g': 3, 'strategy': 'diagonal'}
                         if automatic else {'k': args.concurrency or 1, 'g': args.replicas or 1,
                                            'mode': 'quick-test' if args.quick_test else 'fixed'})
            counts = {'state': 'complete', 'episodes': 1 if args.quick_test else 1000,
                      'total_steps': 100, 'successes': 0, 'success_rate': 0.0}
            if not args.quick_test and failure == 'incomplete':
                counts['episodes'] = 999
            tasks = [dict(task=task, episodes=20, successes=0, success_rate=0.0)
                     for task in ROBOTWIN_ALL_TASKS]
            runtime.write_json(args.output_dir / 'result.json', {
                'result': counts, 'official_result': {'tasks': tasks}, 'autotune': selection})
            if args.quick_test or failure != 'parity':
                runtime.write_json(Path(env['GROUNDINGPI_VERIFY_PATH'].format(pid=len(calls))),
                                   {'native_inference_parity': True})
            if not args.quick_test and failure == 'runtime-error':
                (args.output_dir / 'errors.jsonl').write_text('{"error": "test failure"}\n')

        monkeypatch.setattr(runtime, 'run', run)
        monkeypatch.setattr(sys, 'argv', ['evaluate', '--checkpoint', str(checkpoint),
                                        '--output', str(output), '--cache-source', str(cache),
                                        '--gpus', '2,5', *options])
        if failure:
            with pytest.raises(RuntimeError, match='Incomplete or errored'):
                evaluator.main()
        else:
            evaluator.main()
        return output, calls

    return invoke


@pytest.mark.parametrize('options,workers', [([], 2), (['--concurrency', '5'], 5), (['--autotune'], None)])
def test_scheduling_preserves_smokes_and_records_actual_selection(launch, options, workers):
    output, calls = launch(options)
    assert [(args.suite, args.quick_test) for args, _ in calls] == [
        ('demo_clean', True), ('demo_randomized', True),
        ('demo_clean', False), ('demo_randomized', False)]
    for args, devices in calls:
        assert devices == ('2' if args.quick_test else '2,5')
        assert args.concurrency == (None if args.quick_test else workers)
        assert args.replicas == (None if args.quick_test or workers is None else 2)
        assert args.episodes == (None if args.quick_test else 20)
    summary = json.loads((output / 'summary.json').read_text())
    provenance = json.loads((output / 'provenance.json').read_text())
    assert summary['state'] == 'complete'
    for record in (summary, provenance):
        assert record['autotune'] == (workers is None)
        assert record['concurrency'] == workers
        assert record['replicas'] == (None if workers is None else 2)
    for suite in evaluator.SUITES:
        native = json.loads((output / suite / 'result.json').read_text())
        assert summary['suites'][suite]['autotune'] == native['autotune']
        assert summary['suites'][suite]['result']['episodes'] == 1000
    policy = json.loads((output / 'policy.json').read_text())
    assert Path(policy['command'][1]).name == 'roboscope_policy.py'


def test_autotune_rejects_fixed_concurrency_before_creating_output(tmp_path, monkeypatch, capsys):
    output = tmp_path / 'unused'
    monkeypatch.setattr(sys, 'argv', ['evaluate', '--output', str(output), '--autotune', '--concurrency', '2'])
    with pytest.raises(SystemExit) as error:
        evaluator.main()
    assert error.value.code == 2
    assert 'not allowed with argument' in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize('failure', ['incomplete', 'parity', 'runtime-error'])
def test_autotune_keeps_existing_result_validation(launch, failure):
    output, _ = launch(['--autotune'], failure=failure)
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['state'] == 'failed'
    assert not summary['suites']


@pytest.mark.parametrize('padding', ['current_at_end', 'current_in_place'])
def test_shared_replica_history_matches_isolated_episodes(runtime, monkeypatch, padding):
    from examples.simBenchmarks.Robotwin.eval_files.roboscope_policy import ConcurrentGroundingPIPolicy
    import policy as native

    monkeypatch.setattr(native, 'build_example', lambda features, *args: {
        'image': [np.full((1, 1, 3), features['value'], dtype=np.float32)]})

    def predict(self, example):
        self.verifications = getattr(self, 'verifications', 0) + int(not self.verified)
        self.verified = True
        value = sum(image[0, 0, 0] for image in example['image'])
        return (np.arange(32, dtype=np.float32) + value)[:, None]

    monkeypatch.setattr(native.GroundingPIPolicy, '_predict', predict)
    model = object()

    def configure(cls):
        instance = cls()
        instance.wrapper = model
        instance.benchmark = 'robotwin'
        instance.config = {}
        instance.history_frames = 4
        instance.history_stride = 40
        instance.history_padding = padding
        instance.chunk_size = 8
        return instance

    shared = configure(ConcurrentGroundingPIPolicy)
    isolated = {name: configure(native.GroundingPIPolicy) for name in ('a', 'b')}
    for name, instance in isolated.items():
        context = SimpleNamespace(episode_id=name)
        instance.reset(context)
        shared.reset(context)
    for step in range(0, 168, 8):
        for name, instance in isolated.items():
            observation = SimpleNamespace(episode_id=name, step=step,
                                          features={'value': step + (1000 if name == 'b' else 0)})
            np.testing.assert_array_equal(shared.act(observation).actions, instance.act(observation).actions)
    assert all(instance.wrapper is model for instance in shared.episodes.values())
    assert sum(getattr(instance, 'verifications', 0) for instance in shared.episodes.values()) == 1
    shared.end_episode('a')
    observation = SimpleNamespace(episode_id='b', step=168, features={'value': 1168})
    np.testing.assert_array_equal(shared.act(observation).actions, isolated['b'].act(observation).actions)
    shared.reset(SimpleNamespace(episode_id='a'))
    assert shared.episodes['a'].image_history == {}
    assert shared.episodes['a'].pending_actions is None
    assert shared.episodes['b'].next_step == 176
    with pytest.raises(ValueError, match='consecutive'):
        shared.act(SimpleNamespace(episode_id='a', step=8, features={'value': 8}))
    shared.end_episode('a')
    with pytest.raises(ValueError, match='reset'):
        shared.act(SimpleNamespace(episode_id='a', step=0, features={'value': 0}))
    shared.reset(None)
    assert not shared.episodes
