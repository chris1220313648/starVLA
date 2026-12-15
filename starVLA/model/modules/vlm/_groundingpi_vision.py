"""Instance-local adaptations for GroundingPI's MoonViT RGB and token formats."""

import warnings
from copy import copy
from functools import partial
from importlib import import_module

import torch
import torch.distributed as dist
from torch.nn import functional as F

from starVLA.model.pim_infra import resolve_infra
from ._moonvit_rope import install_vision_rope


def install_vision_infra(model, config):
    if config.framework.name != "GroundingPIPI05" or not config.framework.get("infra"):
        return
    infra = resolve_infra(config)
    if not config.framework.infra.get("enabled", False):
        return
    visual = model.model.visual
    # Keep MoonViT's position interpolation eager for the original BF16 rounding.
    tower = getattr(visual, "vision_tower", None)
    position = getattr(getattr(tower, "patch_embed", None), "pos_emb", None)
    if position is not None and hasattr(torch.compiler, "set_stance"):
        position.forward = torch.compiler.set_stance("force_eager")(position.forward)
    install_projector(getattr(visual, "projector", None), infra.projector)
    install_vision_rope(visual, infra.vision_rope)


def rgb8_processor(image_processor):
    """Make an image-only copy. Preserve the native resize/pad, NaViT layout and grids."""
    cfg = getattr(image_processor, "media_proc_cfg", None)
    if (not isinstance(cfg, dict) or getattr(image_processor, "patch_size", None) != 14
            or cfg.get("image_mean") != [0.5] * 3 or cfg.get("image_std") != [0.5] * 3
            or not hasattr(image_processor, "_normalize_and_patchify")):
        return image_processor
    patchify = getattr(import_module(type(image_processor).__module__), "navit_patchify", None)
    if patchify is None:
        return image_processor
    # The native processor ignores do_normalize. Only replace this step on
    # the copy used by the image collator, never on the shared video processor.
    result = copy(image_processor)
    result._normalize_and_patchify = partial(patchify, patch_size=result.patch_size)
    return result


def normalize_rgb8(pixels):
    # Runs after the nonblocking transfer, before get_image_features casts inputs.
    # Equivalent to (p / 255 - 0.5) * 2. Centering first avoids CUDA scalar
    # reciprocal rounding at p=127 and matches the CPU path for all 256 values.
    return pixels.float().sub_(127.5).mul_(2.0 / 255.0).to(torch.bfloat16)


def _project_tokens(projector, features):
    # Normalize each 1024-D patch before folding the 2x2 neighborhood into a token.
    x = projector.pre_norm(features).reshape(features.shape[0], projector.input_size)
    return projector.post_norm(projector.fc2(projector.act(projector.fc1(x))))


def _bucket_size(length):
    # Use 8 equal buckets per power-of-two interval, with <= 12.5% extra tokens.
    step = 1 << max(0, length.bit_length() - 4)
    return (length + step - 1) // step * step


def _merged_projector(projector, compiled, buckets, original, features):
    if not projector.training or not torch.is_grad_enabled():
        return original(features)
    if not features:
        return []
    for item in features:
        if item.ndim != 3 or item.shape[1] * item.shape[2] != projector.input_size:
            raise ValueError(f"Invalid merged feature shape {tuple(item.shape)} for {projector.input_size} inputs")
    lengths = [x.shape[0] for x in features]
    x = torch.cat(features, dim=0)
    n = x.shape[0]
    bucket = _bucket_size(n)
    # Rare sizes and non-CUDA callers keep the same merged eager path.
    if (compiled is not None and x.is_cuda
            and n and (bucket in buckets or len(buckets) < 4)):
        buckets.add(bucket)
        if bucket != n:
            x = F.pad(x, (0, 0, 0, 0, 0, bucket - n))
        out = compiled(projector, x)[:n]
    else:
        out = _project_tokens(projector, x)
    return list(out.split(lengths, dim=0))


def install_projector(projector, mode):
    """Reuse the original parameters and state_dict keys, wrapping only forward."""
    if mode == "original":
        return
    if mode not in ("merged", "compile"):
        raise ValueError(f"Unknown projector mode: {mode}")
    if not all(hasattr(projector, key) for key in ("pre_norm", "input_size", "fc1", "act", "fc2", "post_norm")):
        return
    # ZeRO-2 reduces gradients in arrival order. Eager and AOTAutograd
    # produce different projector parameter orders. Rank-local bucket fallback
    # must therefore never mix them in a distributed training step.
    if mode == "compile" and dist.is_initialized() and dist.get_world_size() > 1:
        if dist.get_rank() == 0:
            warnings.warn("Distributed PI05 uses merged projector to keep gradient order identical across ranks.")
        mode = "merged"
    compiled = torch.compile(_project_tokens, dynamic=False) if mode == "compile" else None
    projector.forward = partial(_merged_projector, projector, compiled, set(), projector.forward)
