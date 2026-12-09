from unittest.mock import patch

import torch
from torch import nn
from transformers import BatchFeature, Qwen3VLConfig, Qwen3VLForConditionalGeneration

from starVLA.model.framework.VLM4A import Qwen3VLPI05 as pi05
from starVLA.model.modules.vlm.GroundingPI import PimBatchPrefix


def tiny_model_and_inputs():
    torch.manual_seed(42)
    config = Qwen3VLConfig(
        text_config=dict(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         rope_parameters=dict(rope_type="default", rope_theta=10000,
                                              mrope_section=[2, 1, 1], mrope_interleaved=True)),
        vision_config=dict(depth=3, hidden_size=32, intermediate_size=64, num_heads=4,
                           out_hidden_size=32, patch_size=2, temporal_patch_size=1,
                           spatial_merge_size=2, num_position_embeddings=16,
                           deepstack_visual_indexes=[0, 1, 2]),
        image_token_id=20, video_token_id=21, vision_start_token_id=22, vision_end_token_id=23,
        attn_implementation="sdpa",
    )
    interface = nn.Module()
    interface.model = Qwen3VLForConditionalGeneration(config)
    with patch.object(pi05, "Qwen3VLPIMInterface", return_value=interface):
        model = pi05.Qwen3VLPI05({"framework": {
            "qwenvl": {"attn_implementation": "sdpa", "enable_gradient_checkpointing": True},
            "action_model": {"action_dim": 2, "action_horizon": 3, "state_dim": 3,
                             "expert_width": 16, "expert_mlp_dim": 32},
        }})
    # One left-padded single-image prompt and one two-image prompt, each image a 2x2 token grid.
    image = [22, 20, 20, 20, 20, 23]
    ids = torch.tensor([[0] * 6 + [1] + image + [2], [1] + image + image + [2]])
    text = dict(input_ids=ids, attention_mask=ids.ne(0))
    images = dict(image_grid_thw=torch.tensor([[1, 4, 4]] * 3), pixel_values=torch.randn(48, 12))
    prefix = PimBatchPrefix(text, images, [1, 2])
    examples = [dict(pim_prefix=prefix, pim_row=i) for i in range(2)]
    return model, BatchFeature({**text, **images}), examples


def test_prefix_cache_matches_native_qwen3vl():
    model, inputs, examples = tiny_model_and_inputs()
    model.eval()
    with torch.no_grad():
        native = model.qwen_vl_interface.model.model(
            **inputs, mm_token_type_ids=inputs.input_ids.eq(20).int(), use_cache=True,
        ).past_key_values
        cache = model.prefix_cache(model.prepare_prefix(examples))
    assert len(native.layers) == len(cache) == 4
    for (keys, values), native_layer in zip(cache, native.layers):
        for actual, expected in ((keys, native_layer.keys), (values, native_layer.values)):
            # K/V are [batch, heads, sequence, head_dim]. Padding has no consumer.
            torch.testing.assert_close(actual.transpose(1, 2)[inputs.attention_mask],
                                       expected.transpose(1, 2)[inputs.attention_mask],
                                       atol=1e-6, rtol=1e-5)


def test_training_velocity_matches_cached_inference():
    model, _, examples = tiny_model_and_inputs()
    noise, time, state = torch.randn(2, 3, 2), torch.tensor([.3, .7]), torch.randn(2, 3)
    model.train()
    prefix = model.prepare_prefix(examples)
    joint = model.velocity(prefix, noise, time, state=state)
    joint.square().mean().backward()
    for parameter in (model.visual.blocks[0].attn.qkv.weight,
                      model.language_model.layers[0].self_attn.k_proj.weight,
                      model.action_model.layers[0].self_attn.q_proj.weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad)
    model.eval()
    with torch.no_grad():
        prefix = model.prepare_prefix(examples)
        cached = model.velocity(prefix, noise, time, cache=model.prefix_cache(prefix), state=state)
    torch.testing.assert_close(joint.detach(), cached, atol=1e-6, rtol=1e-5)
