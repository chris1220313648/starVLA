"""Opt-in PI05 pretraining paths. Absent settings keep existing checkpoints unchanged."""
import os
from dataclasses import dataclass

PIM_FRAMEWORKS = ("GroundingPIPI05", "Qwen3VLPI05")


@dataclass(frozen=True)
class PimInfra:
    action_bf16: bool = False
    action_out_tf32: bool = False
    uint8_processor: bool = False
    projector: str = "original"
    vision_rope: str = "original"
    prefix_mlp_unpad: bool = False


def resolve_infra(config):
    framework = config.get("framework", {})
    options = framework.get("infra") or {}
    name = framework.get("name")

    def flag(key):
        value = options.get(key, False)
        if not isinstance(value, bool):
            raise ValueError(f"framework.infra.{key} must be a boolean")
        return value

    def mode(key, choices):
        value = options.get(key, "original")
        if value not in choices:
            raise ValueError(f"framework.infra.{key} must be one of {choices}")
        return value

    if name not in PIM_FRAMEWORKS or not flag("enabled"):
        return PimInfra()
    grounding = name == "GroundingPIPI05"
    return PimInfra(
        action_bf16=flag("action_bf16"),
        action_out_tf32=flag("action_out_tf32"),
        prefix_mlp_unpad=flag("prefix_mlp_unpad"),
        uint8_processor=grounding and flag("uint8_processor"),
        projector=mode("projector", ("original", "merged", "compile")) if grounding else "original",
        vision_rope=mode("vision_rope", ("original", "real", "compile")) if grounding else "original",
    )


def configure_training_infra(config):
    """Call once per training process, before loading the remote-code vision backbone."""
    framework = config.get("framework", {})
    if framework.get("name") not in PIM_FRAMEWORKS or framework.get("infra") is None:
        return
    import torch

    options = resolve_infra(config)
    if not framework["infra"].get("enabled", False):
        # Restore the old pretraining launcher's behavior, including native position interpolation.
        os.environ["TORCHDYNAMO_DISABLE"] = "1"
    if options.action_out_tf32:
        # Process-wide policy affects every eligible FP32 GEMM, including backward.
        torch.backends.cuda.matmul.allow_tf32 = True
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"[PI05] {options} allow_tf32={torch.backends.cuda.matmul.allow_tf32} "
              f"TORCHDYNAMO_DISABLE={os.environ.get('TORCHDYNAMO_DISABLE', 'unset')}", flush=True)
