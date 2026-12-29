"""Regression tests for verified CoT-to-action loading and RoboTwin checkpoint selection."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from examples.simBenchmarks.Robotwin.pim03.prepare import configure
from examples.simBenchmarks.Robotwin.pim03.report import STEPS, verify
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils


def test_epoch_plan(tmp_path):
    index = dict(episodes=[None] * 2500, total_samples=549787, action_representation='state_rel_so3',
                 action_horizon=32)
    cfg = configure(tmp_path, tmp_path / 'pretrained.pt', index)
    data, trainer = cfg.datasets.vla_data, cfg.trainer
    assert data.pad_epoch_to_batch_size == data.global_batch_size == 128
    assert trainer.updates_per_epoch == 4296
    assert trainer.max_train_steps == 42960
    assert trainer.link_final_checkpoint and trainer.verify_pretrained_action_model
    assert list(range(trainer.save_interval, trainer.max_train_steps + 1, trainer.save_interval)) == STEPS
    with pytest.raises(ValueError, match='complete Clean'):
        configure(tmp_path, tmp_path / 'pretrained.pt', dict(index, total_samples=549786))


def test_verified_transfer_only_allows_cot_head(tmp_path):
    model = nn.Module()
    model.action_model = nn.Linear(2, 1)
    model.encoder = nn.Linear(3, 2)
    state = dict(model.state_dict())
    state['qwen_vl_interface.model.lm_head.weight'] = torch.ones(1)
    path = tmp_path / 'source.pt'
    torch.save(state, path)
    load = TrainerUtils.load_pretrained_backbones
    with pytest.raises(RuntimeError, match='Unexpected key'):
        load(model, str(path), verify_action_model=True)
    model.action_model.weight.data.zero_()
    load(model, str(path), verify_action_model=True, drop_pretrained_lm_head=True)
    assert torch.equal(model.action_model.weight, torch.load(path, weights_only=True)['action_model.weight'])
    del state['encoder.weight']
    torch.save(state, path)
    with pytest.raises(RuntimeError, match='Missing key'):
        load(model, str(path), verify_action_model=True, drop_pretrained_lm_head=True)


def test_final_checkpoint_is_reused_and_verified(tmp_path, monkeypatch):
    monkeypatch.setenv('STARVLA_DISABLE_DEEPSPEED', '1')
    from starVLA.training.train_starvla import VLATrainer

    cfg = configure(tmp_path, tmp_path / 'init.pt',
                    dict(episodes=[None]*2500, total_samples=549787, action_representation='state_rel_so3',
                         action_horizon=32))
    cfg.output_dir = str(tmp_path)
    accel = SimpleNamespace(is_main_process=True, print=print, wait_for_everyone=lambda: None)
    trainer = VLATrainer(cfg, nn.Linear(2, 2), SimpleNamespace(batch_size=16), None, None, accel)
    trainer.checkpoint_dir = str(tmp_path / 'checkpoints')
    (tmp_path / 'checkpoints').mkdir()
    for step in STEPS:
        trainer.completed_steps = step
        trainer._save_checkpoint()
    trainer._finalize_training()
    (tmp_path / 'metrics.jsonl').write_text(json.dumps(dict(step=42960, epoch=10, global_batch_size=128,
                                                          action_dit_loss=0.05)))
    (tmp_path / 'health.jsonl').write_text(json.dumps(dict(step=42900, stop=False)))
    assert (tmp_path / 'final_model/pytorch_model.pt').is_symlink()
    assert verify(tmp_path)[2].name == 'steps_42960_pytorch_model.pt'
    (tmp_path / 'checkpoints/steps_1_pytorch_model.pt').touch()
    with pytest.raises(ValueError, match='four'):
        verify(tmp_path)


def test_cot_recipe_changes_only_supervision(tmp_path):
    from omegaconf import OmegaConf
    from examples.simBenchmarks.Robotwin.pim03.report import cot_metrics
    index = dict(episodes=[None] * 2500, total_samples=549787, action_representation='state_rel_so3',
                 action_horizon=32)
    control = configure(tmp_path, tmp_path / 'pretrained.pt', index)
    index.update(cot_root='annotations', cot_profile='groundingpi_extended', cot_file='cot.arrow',
                 cot_prompt='Head boxes and world XYZ', image_input_mode='multi_view', cot_eligible_frames=549787)
    cfg = configure(tmp_path, tmp_path / 'pretrained.pt', index)
    assert not cfg.trainer.drop_pretrained_lm_head and cfg.framework.cot_loss_weight == .1
    assert cfg.framework.cot_training_mode == 'robotwin_multiview_v1'
    for key in ('cot_profile', 'cot_loss_weight', 'cot_training_mode', 'cot_prompt'):
        del cfg.framework[key]
    for key in ('cot_profile', 'cot_root'):
        del cfg.datasets.vla_data[key]
    cfg.trainer.drop_pretrained_lm_head = True
    assert OmegaConf.to_container(control) == OmegaConf.to_container(cfg)
    row = dict(cot_loss=1., action_dit_loss=.02, total_loss=.12, global_batch_size=128, cot_samples=128)
    cot_metrics([row])
    with pytest.raises(ValueError):
        cot_metrics([dict(row, cot_samples=127)])
    with pytest.raises(ValueError):
        cot_metrics([dict(row, total_loss=.02)])


def test_paired_comparison_requires_matching_seeds(tmp_path):
    from examples.simBenchmarks.Robotwin.pim03.compare import SUITES, compare
    a, b = tmp_path / 'control', tmp_path / 'cot'
    for root, wins in ((a, 8), (b, 9)):
        output = root / 'eval'
        output.mkdir(parents=True)
        (output/'summary.json').write_text(json.dumps(dict(state='complete', suites=SUITES)))
        (output/'provenance.json').write_text(json.dumps(dict(policy_sha256='same', checkpoint_sha256=root.name,
                                                                episodes_per_task=20,
                                                                concurrency=16, replicas=8)))
        seeds = {}
        for suite in SUITES:
            completed = output / suite / 'queue/completed'
            completed.mkdir(parents=True)
            for ordinal in range(100):
                (completed / f'item-{ordinal:06d}-hash.json').write_text('{"metadata": {}}')
            tasks = [dict(task=f'task{i}', episodes=20, successes=wins) for i in range(50)]
            records = {f'{suite}-task{i}-episode-{j:04d}': j < wins for i in range(50) for j in range(20)}
            result = dict(result=dict(state='complete', episodes=1000, successes=wins * 50),
                          record_success=records, official_result=dict(tasks=tasks))
            (output/suite/'result.json').write_text(json.dumps(result))
            seeds.update({f'seed-cache/{suite}/task{i}.pkl': 'same' for i in range(50)})
        (output/'seed-hashes.json').write_text(json.dumps(seeds))
    rows = compare(a, b)
    assert len(rows) == 102 and all(r['delta_pp'] == 5 for r in rows)
    from examples.simBenchmarks.Robotwin.pim03.replay import recovered_records
    key = 'demo_clean-task0-episode-0009'
    group = 'demo_clean-task0-episodes-0000-0010'
    failed = a / 'eval/demo_clean/queue/completed/item-000000-hash.json'
    failed.write_text(json.dumps(dict(item_id=group, metadata={'failed': True}, records=[
        dict(record_id=key, steps=0, metadata={}),
        dict(record_id='demo_clean-task0-episode-0008', steps=100, metadata={'seed': 101})])))
    with pytest.raises(FileNotFoundError):
        compare(a, b)
    retry = b / 'replays/baseline' / group
    (retry / 'queue/completed').mkdir(parents=True)
    hits = {f'demo_clean-task0-episode-{i:04d}': True for i in range(10)}
    (retry/'result.json').write_text(json.dumps(dict(result=dict(state='complete'), record_success=hits)))
    (retry/'queue/completed/item-000000-hash.json').write_text(json.dumps(dict(
        item_id=group, metadata={}, records=[dict(record_id=k, success=v, metadata={'seed': 101})
                                             for k, v in hits.items()])))
    patch = recovered_records(retry, group, [key])
    assert patch == {key: True}
    (retry/'recovered.json').write_text(json.dumps(dict(records=patch, checkpoint_sha256=a.name)))
    rows = compare(a, b)
    assert rows[0]['replayed_baseline'] == 1 and rows[0]['delta_pp'] == 4.9
    assert rows[1]['delta_pp'] == 0
    import shutil
    c = tmp_path / 'third'
    shutil.copytree(b / 'eval', c / 'eval')
    from examples.simBenchmarks.Robotwin.pim03.replay import replay
    provenance = a / 'eval/provenance.json'
    import hashlib
    provenance.write_text(json.dumps(dict(json.loads(provenance.read_text()), policy_path=__file__,
                                         policy_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))
    for root in (b, c):
        (root / 'eval/provenance.json').write_text(provenance.read_text())
    replay(a, c, None, None, 'baseline', b / 'replays/baseline')
    triple = compare(a, c, extended=b)
    assert triple[0]['delta_pp'] == 4.9 and triple[0]['delta_vs_extended_pp'] == 0
    assert triple[0]['replayed_baseline'] == 1 and triple[0]['replayed_extended'] == 0
    (b/'eval/seed-hashes.json').write_text('{}')
    with pytest.raises(ValueError, match='seeds differ'):
        compare(a, b)
    with pytest.raises(ValueError, match='seeds differ'):
        compare(a, c, extended=b)
