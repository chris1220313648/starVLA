import json
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from starVLA.training.pim_validation import evaluate_pim


def examples():
    masks = [
        [[True, False], [False, False]],
        [[True, True], [False, False]],
        [[True, True], [True, True]],
    ]
    return [dict(validation_index=i, action=np.zeros((2, 2), dtype=np.float32), action_mask=np.array(mask))
            for i, mask in enumerate(masks)]


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs_by_id = {}

    def forward(self, examples, noise, time):
        assert not self.training and not torch.is_grad_enabled()
        for row, example in enumerate(examples):
            self.inputs_by_id[example["validation_index"]] = (noise[row].clone(), time[row].clone())
        counts = [np.broadcast_to(np.asarray(e["action_mask"]).reshape(2, -1), (2, 2)).sum() for e in examples]
        return {"action_loss": torch.tensor(np.average([e["validation_index"] + 1 for e in examples], weights=counts))}

    def predict_action(self, examples, noise):
        predicted = []
        for row, example in enumerate(examples):
            idx = example["validation_index"]
            assert torch.equal(noise[row], self.inputs_by_id[idx][0])
            mask = np.asarray(example["action_mask"]).reshape(2, -1)
            predicted.append(np.where(np.broadcast_to(mask, (2, 2)), idx + 1, 999))
        return {"normalized_actions": np.stack(predicted)}


def test_masked_metrics_unique_inputs_and_training_rng():
    data = examples()
    model = Policy()
    rng = torch.get_rng_state()
    metrics = evaluate_pim(model, DataLoader(data, batch_size=2, collate_fn=list), torch.device("cpu"), 42)
    assert metrics == pytest.approx({"val/flow_loss": 17 / 7, "val/action_mse": 45 / 7,
                                     "val/samples": 3, "val/valid_elements": 7})
    assert model.training and torch.equal(rng, torch.get_rng_state())
    first_inputs = dict(model.inputs_by_id)
    reordered = DataLoader(data, batch_size=1, sampler=[2, 0, 1], collate_fn=list)
    assert evaluate_pim(model, reordered, torch.device("cpu"), 42) == pytest.approx(metrics)
    for idx, (noise, time) in model.inputs_by_id.items():
        assert torch.equal(noise, first_inputs[idx][0]) and torch.equal(time, first_inputs[idx][1])

    data[0]["action_mask"] = np.array([True, False])
    single = evaluate_pim(model, DataLoader(data[:1], collate_fn=list), torch.device("cpu"), 42)
    assert single["val/valid_elements"] == 2 and single["val/action_mse"] == 1


def _gloo_metrics(rank, world, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world, timeout=timedelta(seconds=30))
    try:
        for data in (examples(), examples()[:1]):
            loader = DataLoader(data, batch_size=1, sampler=range(rank, len(data), world), collate_fn=list)
            result = evaluate_pim(Policy(), loader, torch.device("cpu"), 42)
            assert result["val/samples"] == len(data)
            assert result["val/action_mse"] == pytest.approx(45 / 7 if len(data) == 3 else 1)
            assert result["val/flow_loss"] == pytest.approx(17 / 7 if len(data) == 3 else 1)
    finally:
        dist.destroy_process_group()


def test_distributed_uneven_manifest_and_empty_rank(tmp_path):
    torch.multiprocessing.start_processes(_gloo_metrics, args=(2, (tmp_path / "rendezvous").as_uri()),
                                         nprocs=2, start_method="spawn")


def test_resumed_optimizer_step_runs_held_out_validation_and_logs(tmp_path, monkeypatch):
    monkeypatch.setenv("STARVLA_DISABLE_DEEPSPEED", "1")
    from starVLA.training.train_starvla import VLATrainer
    from starVLA.training.trainer_utils.experiment_logger import ExperimentLogger

    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=100))

    def run(start_step, stop_step):
        config = OmegaConf.create(dict(output_dir=str(tmp_path), datasets=dict(vla_data={}), trainer=dict(
            max_train_steps=stop_step, eval_interval=2, logging_frequency=10, save_interval=10)))
        accelerator = SimpleNamespace(sync_gradients=False, is_main_process=True, is_local_main_process=False,
                                      device=torch.device("cpu"), num_processes=1, gradient_accumulation_steps=2)
        trainer = VLATrainer(
            config, Policy(), DataLoader(range(10), batch_size=1), SimpleNamespace(param_groups=[]),
            None, accelerator, validation_dataloader=DataLoader(examples(), batch_size=2, collate_fn=list),
        )
        trainer.experiment_logger = ExperimentLogger(config, accelerator)
        trainer.completed_steps = start_step
        trainer._log_training_config = Mock()
        trainer._finalize_training = Mock()
        trainer._get_next_batch = Mock(return_value=[])

        def train_step(batch):
            trainer.accelerator.sync_gradients = trainer._get_next_batch.call_count % 2 == 0
            return {"action_dit_loss": 1.0}

        trainer._train_step = train_step
        trainer.train()
        assert trainer._get_next_batch.call_count == 2 * (stop_step - start_step)

    run(0, 4)
    run(4, 6)
    records = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [record["step"] for record in records] == [2, 4, 6]
    assert all(record["global_batch_size"] == 2 for record in records)
    assert all(record["val/samples"] == 3 for record in records)
    assert all(record["timing/validation"] > 0 and record["timing/optimizer_step"] > 0 for record in records)
