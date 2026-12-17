"""Held-out flow-matching and action prediction metrics for PIM pretraining."""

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


@torch.inference_mode()
def evaluate_pim(model, dataloader, device, seed):
    """Evaluate this rank's unique manifest rows on replicated (ZeRO-2) weights."""
    flow_sum = action_sum = 0.0
    valid_elements = samples = 0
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
                    loss = model(examples, noise=noise, time=times)["action_loss"]
                    predictions = model.predict_action(examples, noise=noise)["normalized_actions"]
                if predictions.shape != actions.shape or mask.shape != actions.shape:
                    raise ValueError("PIM validation predictions and masks must match the action targets")
                count = int(mask.sum())
                flow_sum += loss.item() * count
                error = np.subtract(predictions[mask], actions[mask], dtype=np.float64)
                action_sum += np.square(error).sum()
                valid_elements += count
                samples += len(examples)
    finally:
        model.train(was_training)

    totals = torch.tensor([flow_sum, action_sum, valid_elements, samples], device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(totals)
    flow_sum, action_sum, valid_elements, samples = totals.tolist()
    if samples != len(dataloader.dataset) or valid_elements == 0:
        raise ValueError(f"Incomplete PIM validation: evaluated {int(samples)} of {len(dataloader.dataset)} samples "
                         f"with {int(valid_elements)} valid elements")
    if not np.isfinite([flow_sum, action_sum]).all():
        raise FloatingPointError("PIM validation produced a non-finite metric")
    return {
        "val/flow_loss": flow_sum / valid_elements,
        "val/action_mse": action_sum / valid_elements,
        "val/valid_elements": int(valid_elements),
        "val/samples": int(samples),
    }
