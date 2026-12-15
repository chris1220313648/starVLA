"""Instance-local optimization for GroundingPI's MoonViT vision tower."""

import sys
from functools import lru_cache, partial

import torch


def _rotate(x, cos, sin):
    # The two components of a complex value occupy adjacent head dimensions.
    a, b = x.unflatten(-1, (cos.shape[-1], 2)).unbind(-1)
    a, b = a.float(), b.float()
    real = (a * cos - b * sin).to(x.dtype)
    imag = (a * sin + b * cos).to(x.dtype)
    return torch.stack((real, imag), dim=-1).flatten(-2)


def rotate_qk_real(q, k, angles):
    """Rotate packed Q/K, retaining the FP32 angles shared across all heads."""
    if torch.compiler.is_compiling():
        # Keep the head width static to avoid a materialized copy in backward.
        torch._dynamo.mark_static(q, -1)
        torch._dynamo.mark_static(k, -1)
    cos, sin = angles.unsqueeze(-3).unbind(-1)
    return _rotate(q, cos, sin), _rotate(k, cos, sin)


@lru_cache(maxsize=2)
def get_rotation(mode):
    if mode == "real":
        return rotate_qk_real
    if mode == "compile":
        # The packed patch count varies even for a fixed number of training samples.
        return torch.compile(rotate_qk_real, dynamic=True, fullgraph=True)
    raise ValueError(f"Unknown MoonViT RoPE mode: {mode!r}")


def _attention_qkvpacked(block, x, cu_seqlens, max_seqlen, rope_freqs_cis=None, *,
                         rotate, attention, original):
    # Only replace the MoonViT packed CUDA path. Preserve the native method on
    # other inputs (including CPU) and leave the remote module globals untouched.
    if (not block.training or not torch.is_grad_enabled() or not x.is_cuda
            or x.ndim != 2 or rope_freqs_cis is None
            or rope_freqs_cis.dtype != torch.complex64 or rope_freqs_cis.requires_grad
            or rope_freqs_cis.shape != (x.shape[0], block.hidden_size_per_attention_head // 2)):
        return original(x, cu_seqlens, max_seqlen, rope_freqs_cis)
    packed = block.wqkv(x)
    q, k, v = packed.view(x.shape[0], 3, block.num_heads, block.hidden_size_per_attention_head).unbind(-3)
    # A view of the existing register_buffer-derived table, with no cast or copy.
    q, k = rotate(q, k, torch.view_as_real(rope_freqs_cis))
    out = attention[block.attn_implementation](
        q, k, v, q_cu_seqlens=cu_seqlens, k_cu_seqlens=cu_seqlens,
        max_seqlen_k=max_seqlen, max_seqlen_q=max_seqlen,
        deterministic=block.use_deterministic_attn,
    )
    return block.wo(out)


def install_vision_rope(visual, mode):
    """Install once during model loading, preserving parameter names and checkpointing."""
    if mode == "original":
        return
    rotate = get_rotation(mode)
    encoder = getattr(getattr(visual, "vision_tower", None), "encoder", None)
    if not hasattr(encoder, "rope_2d"):
        return
    for block in getattr(encoder, "blocks", ()):
        if type(block).__name__ != "MoonViTEncoderLayer":
            continue
        module = sys.modules.get(type(block).__module__)
        attention = getattr(module, "VL_VISION_ATTENTION_FUNCTIONS", {})
        if getattr(block, "attn_implementation", None) not in attention:
            continue
        block.attention_qkvpacked = partial(
            _attention_qkvpacked, block, rotate=rotate, attention=attention, original=block.attention_qkvpacked,
        )
