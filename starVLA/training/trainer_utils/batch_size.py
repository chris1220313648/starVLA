"""Batch sizing shared by the launcher, dataloader and VLA trainer."""


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def resolve_batch_size(cfg, world_size: int) -> int:
    """Return the local dataloader batch size without rewriting the input config."""
    world_size = _positive_int("world_size", world_size)
    data = cfg["datasets"]["vla_data"]
    if ("global_batch_size" in data) == ("per_device_batch_size" in data):
        raise ValueError("Set exactly one of datasets.vla_data.global_batch_size or per_device_batch_size")
    if "per_device_batch_size" in data:
        return _positive_int("per_device_batch_size", data["per_device_batch_size"])

    total = _positive_int("global_batch_size", data["global_batch_size"])
    accumulation = cfg.get("trainer", {}).get("gradient_accumulation_steps", 1)
    if _positive_int("gradient_accumulation_steps", accumulation) != 1:
        raise ValueError("global_batch_size requires gradient_accumulation_steps=1")
    local, remainder = divmod(total, world_size)
    if remainder:
        raise ValueError(f"global_batch_size={total} must be divisible by world_size={world_size}")
    return local


def validate_deepspeed_batch_size(engine, cfg, world_size: int) -> None:
    """Check the resolved ZeRO settings before the first update in global-batch mode."""
    data = cfg["datasets"]["vla_data"]
    if "global_batch_size" not in data:
        return
    local = resolve_batch_size(cfg, world_size)
    expected = (local, 1, data["global_batch_size"])
    actual = (
        engine.train_micro_batch_size_per_gpu(),
        engine.gradient_accumulation_steps(),
        engine.train_batch_size(),
    )
    if actual != expected:
        raise RuntimeError(
            f"DeepSpeed batch mismatch (micro batch per GPU, accumulation, global batch): "
            f"expected {expected} for world_size={world_size}, got {actual}"
        )
