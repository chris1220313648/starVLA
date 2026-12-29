"""Held-out flow, action and optional CoT metrics for PIM pretraining."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def _flow_inputs(examples, shape, seed, device):
    # Key random inputs by the manifest row so changing batch size or GPU count
    # preserves the noise and flow time used to evaluate each example.
    noise = np.empty(shape, dtype=np.float32)
    times = np.empty(len(examples), dtype=np.float32)
    for row, example in enumerate(examples):
        rng = np.random.default_rng([seed, example["validation_index"]])
        noise[row] = rng.standard_normal(shape[1:], dtype=np.float32)
        times[row] = 0.001 + 0.999 * rng.beta(1.5, 1.0)
    return torch.from_numpy(noise).to(device), torch.from_numpy(times).to(device)


def _fixed_examples(records, limit):
    """Select by manifest order and GT types only. Failed predictions are eligible."""
    taken = Counter()
    selected = []
    for record in sorted(records, key=lambda r: (r["cohort"], r["validation_index"])):
        kinds = [kind for kind in record["types"] if taken[kind] < limit]
        if kinds:
            taken.update(kinds)
            selected.append(dict(record, selected_for=kinds))
    return selected


def _write_examples(records, limit, output_dir, step):
    from starVLA.dataloader.v00_eef_lerobot import write_atomic

    if dist.is_initialized():
        shards = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
        dist.gather_object(records, shards, dst=0)
        if shards is None:
            return
        records = [row for shard in shards for row in shard]
    path = Path(output_dir) / "validation_examples" / f"step_{step:06d}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = _fixed_examples(records, limit)
    write_atomic(path, "".join(json.dumps(dict(row, step=step), ensure_ascii=False, allow_nan=False) + "\n"
                               for row in rows))


def _generation_metrics(stats, loaders):
    from starVLA.training.pim_cot_metrics import cot_metrics

    # No collectives inside the batch loops. Even ranks with no examples participate here.
    if dist.is_initialized():
        shards = [None] * dist.get_world_size()
        dist.all_gather_object(shards, stats)
        stats = {name: Counter() for name in loaders}
        for shard in shards:
            for name in loaders:
                stats[name].update(shard[name])
    metrics = {}
    for name, loader in loaders.items():
        count = stats[name]["cot_generated"]
        if count != len(loader.dataset):
            raise ValueError(f"Incomplete {name} generation: {count} of {len(loader.dataset)}")
        if name == "val_geom":
            metrics["val_geom/samples"] = count
        metrics.update({f"{name}/{key}": value for key, value in cot_metrics(stats[name]).items()})
    return metrics


@torch.inference_mode()
def evaluate_pim(model, dataloader, device, seed, *, generate=False, max_new_tokens=512,
                 geometry_dataloader=None, examples_per_type=8, output_dir=None, step=0):
    """Evaluate this rank's unique manifest rows on replicated (ZeRO-2) weights."""
    flow_sum = action_sum = cot_sum = 0.0
    valid_elements = samples = cot_tokens = cot_samples = 0
    loaders = {"val": dataloader}
    if geometry_dataloader is not None:
        if not generate:
            raise ValueError("Geometry validation requires CoT generation")
        loaders["val_geom"] = geometry_dataloader
    stats = {name: Counter() for name in loaders}
    records = []

    def generate_batch(examples, cohort):
        nonlocal records
        from starVLA.training.pim_cot_metrics import score_cot

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            predictions = model.predict_cot(examples, max_new_tokens=max_new_tokens)
        for example, prediction in zip(examples, predictions, strict=True):
            counts, row = score_cot(example, prediction)
            stats[cohort].update(counts)
            if examples_per_type and output_dir is not None:
                records.append(dict(row, cohort=cohort))
        records = _fixed_examples(records, examples_per_type)

    was_training = model.training
    model.eval()
    try:
        # A plain DataLoader may draw its worker base seed from torch's CPU RNG.
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            for examples in dataloader:
                actions = np.stack([example["action"] for example in examples])
                mask = np.stack([example["action_mask"] for example in examples]).astype(bool, copy=False)
                if mask.shape == actions.shape[:2]:
                    mask = np.broadcast_to(mask[..., None], actions.shape)
                noise, times = _flow_inputs(examples, actions.shape, seed, device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    output = model(examples, noise=noise, time=times)
                    predictions = model.predict_action(examples, noise=noise)["normalized_actions"]
                if predictions.shape != actions.shape or mask.shape != actions.shape:
                    raise ValueError("PIM validation predictions and masks must match the action targets")
                count = int(mask.sum())
                flow_sum += output["action_loss"].item() * count
                if "cot_loss" in output:
                    tokens = int(output["cot_tokens"])
                    cot_sum += output["cot_loss"].item() * tokens
                    cot_tokens += tokens
                    cot_samples += int(output["cot_samples"])
                error = np.subtract(predictions[mask], actions[mask], dtype=np.float64)
                action_sum += np.square(error).sum()
                valid_elements += count
                samples += len(examples)
                if generate:
                    generate_batch(examples, "val")
            if geometry_dataloader is not None:
                for examples in geometry_dataloader:
                    generate_batch(examples, "val_geom")
    finally:
        model.train(was_training)

    totals = torch.tensor([flow_sum, action_sum, valid_elements, samples, cot_sum, cot_tokens, cot_samples],
                          device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(totals)
    flow_sum, action_sum, valid_elements, samples, cot_sum, cot_tokens, cot_samples = totals.tolist()
    if samples != len(dataloader.dataset) or valid_elements == 0:
        raise ValueError(f"Incomplete PIM validation: evaluated {int(samples)} of {len(dataloader.dataset)} samples "
                         f"with {int(valid_elements)} valid elements")
    if not np.isfinite([flow_sum, action_sum, cot_sum]).all():
        raise FloatingPointError("PIM validation produced a non-finite metric")
    metrics = {
        "val/flow_loss": flow_sum / valid_elements,
        "val/action_mse": action_sum / valid_elements,
        "val/valid_elements": int(valid_elements),
        "val/samples": int(samples),
    }
    if getattr(model, "cot_loss_weight", 0):
        metrics["val/cot_tokens"] = int(cot_tokens)
        metrics["val/cot_samples"] = int(cot_samples)
        if cot_tokens:
            metrics["val/cot_loss"] = cot_sum / cot_tokens
            metrics["val/total_loss"] = metrics["val/flow_loss"] + model.cot_loss_weight * metrics["val/cot_loss"]
    if generate:
        metrics.update(_generation_metrics(stats, loaders))
        if not np.isfinite(list(metrics.values())).all():
            raise FloatingPointError("PIM CoT validation produced a non-finite metric")
        if examples_per_type and output_dir is not None:
            _write_examples(records, examples_per_type, output_dir, step)
    return metrics
