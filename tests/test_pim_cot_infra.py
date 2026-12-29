"""Check CoT mask reuse and MLP unpadding against the original PI05 training path."""
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model

from starVLA.dataloader.pim_cot import PIM_COT_FRAMES
from starVLA.model.framework.VLM4A import GroundingPIPI05 as pi05
from starVLA.model.framework.VLM4A._pim_flash_mask import JointFlashMasks


def test_text_and_action_layouts_have_different_keys():
    # Row one has a long answer. Row two has the longest public prefix and no answer.
    text = torch.tensor([[1, 1, 1, 1, 1], [0, 1, 1, 1, 1]], dtype=torch.bool)
    public = torch.tensor([[1, 1, 0, 0, 0], [0, 1, 1, 1, 1]], dtype=torch.bool)
    masks = JointFlashMasks.from_batch(public, 2, text_mask=text)
    assert masks.prefix.indices_k.tolist() == [0, 1, 2, 3, 4, 6, 7, 8, 9]
    assert masks.prefix.cu_q.tolist() == masks.prefix.cu_k.tolist() == [0, 5, 9]
    assert masks.prefix.max_q == masks.prefix.max_k == 5
    assert masks.action.indices_k.tolist() == [0, 1, 5, 6, 8, 9, 10, 11, 12, 13]
    assert masks.action.cu_q.tolist() == [0, 2, 4]
    assert masks.action.cu_k.tolist() == [0, 4, 10]
    assert masks.action.max_k == 6 and masks.action.max_q == 2
    # The previous action-only API must still treat all non-padding tokens as public.
    old = JointFlashMasks.from_batch(public, 2)
    torch.testing.assert_close(old.action.indices_k, masks.action.indices_k)
    assert old.prefix.indices_k.tolist() == [0, 1, 6, 7, 8, 9]


class TinyInterface(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model = nn.Module()
        self.model.device = torch.device('cuda')
        self.model.model = nn.Module()
        self.model.model.language_model = Qwen3Model(Qwen3Config(
            hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, vocab_size=64, attention_dropout=0.0))
        self.model.lm_head = nn.Linear(32, 64, bias=False)
        self.model.bfloat16()


def _config(variant):
    return {
        'framework': {
            'cot_training_mode': 'pim_multiview_v1', 'cot_profile': 'all', 'cot_loss_weight': .1,
            'vlm_attention_mode': 'causal', 'cot_infra_benchmark': variant,
            'reuse_pim_attention_mask': variant in ('B', 'C'),
            'infra': {'enabled': True, 'prefix_mlp_unpad': variant == 'C',
                      'action_bf16': True, 'action_out_tf32': True},
            'qwenvl': {'attn_implementation': 'flash_attention_2', 'enable_gradient_checkpointing': True},
            'action_model': {'state_representation': 'continuous_expert_token', 'action_dim': 2,
                             'state_dim': 3, 'action_horizon': 3, 'expert_width': 16, 'expert_mlp_dim': 32},
        },
        'datasets': {'vla_data': {'image_input_mode': 'multi_view'}},
    }


def test_existing_cot_config_stays_on_baseline(monkeypatch):
    # The production recipe has both old PI05 flags set without a benchmark variant.
    cfg = _config('C')
    del cfg['framework']['cot_infra_benchmark']
    monkeypatch.setattr(pi05, 'GroundingPIInterface', TinyInterface)
    assert pi05.GroundingPIPI05(cfg).cot_infra_benchmark == 'A'


@pytest.mark.parametrize('variant,overrides', [
    ('unknown', {}),
    ('B', {'reuse_pim_attention_mask': False}),
    ('B', {'qwenvl': {'attn_implementation': 'sdpa'}}),
    ('C', {'infra': {'enabled': True, 'prefix_mlp_unpad': False}}),
])
def test_reject_inactive_benchmark_variant(monkeypatch, variant, overrides):
    cfg = _config(variant)
    cfg['framework'].update(overrides)
    monkeypatch.setattr(pi05, 'GroundingPIInterface', TinyInterface)
    with pytest.raises(ValueError, match='cot_infra_benchmark'):
        pi05.GroundingPIPI05(cfg)


def _batch(model, lengths, answers, offset=0):
    positions = torch.arange(max(lengths))[None, :] - max(lengths)
    valid = positions >= -torch.tensor(lengths)[:, None]
    supervised = positions >= -torch.tensor(answers)[:, None]
    ids = torch.arange(valid.numel()).reshape_as(valid) + 1
    ids[~valid] = 0
    ids[supervised] += offset
    text = dict(input_ids=ids, attention_mask=valid, prefix_mask=valid & ~supervised,
                labels=ids.masked_fill(~supervised, -100))
    solutions = [str(ids[i, supervised[i]].tolist()) if n else None for i, n in enumerate(answers)]
    prefix = pi05.PimBatchPrefix(text, {}, [1] * len(lengths), solutions=solutions, cot_prompt=model.cot_prompt)
    return [dict(pim_prefix=prefix, pim_row=i, cot=solution, cot_coordinate_frame=PIM_COT_FRAMES['all'],
                 state=np.array([[.2, .5, -.4]]), action=np.zeros((3, 2)), action_mask=np.ones((3, 2), bool))
            for i, solution in enumerate(solutions)]


def _run(variant, lengths, answers):
    torch.manual_seed(42)
    model = pi05.GroundingPIPI05(_config(variant)).cuda().train()
    batch = _batch(model, lengths, answers)
    noise, time = torch.randn(len(lengths), 3, 2), torch.linspace(.1, .9, len(lengths))
    observed = {}
    mlp_shapes = []

    def capture_velocity(module, args, output):
        observed['velocity'] = output.detach()

    def capture_mlp(module, args):
        mlp_shapes.append(args[0].shape[:-1])

    model.action_model.action_out_proj.register_forward_hook(capture_velocity)
    for layer in model.language_model.layers:
        layer.mlp.register_forward_pre_hook(capture_mlp)
    with patch.object(model, '_cot_loss', wraps=model._cot_loss) as loss, \
            patch.object(JointFlashMasks, 'from_batch', wraps=JointFlashMasks.from_batch) as layouts:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(batch, noise=noise, time=time)
        valid = batch[0]['pim_prefix'].text['attention_mask'].cuda()
        observed['tokens'] = loss.call_args.args[0].detach()[valid]
        assert out['cot_samples'].item() == sum(bool(n) for n in answers)
        assert (out['cot_loss'].item() > 0) == any(answers)
        observed.update({key: value.detach() for key, value in out.items()})
        out['total_loss'].backward()
        assert layouts.call_count == int(variant != 'A')  # no per-layer or checkpoint rebuilds

    unpad = variant == 'C' and sum(lengths) <= .9 * valid.numel()
    assert model.cot_infra_stats == {'mask_reuse': variant != 'A', 'mlp_unpad': unpad}
    # Each real layer is visited once in forward and once during checkpoint recomputation.
    expected_shape = (sum(lengths),) if unpad else tuple(valid.shape)
    assert mlp_shapes == [expected_shape] * (2 * len(model.language_model.layers))
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name
            observed['grad.' + name] = parameter.grad.detach()
    assert model.action_model.action_out_proj.weight.grad.norm() > 0
    assert model.language_model.layers[0].self_attn.k_proj.weight.grad.norm() > 0
    if any(answers):
        assert model.language_model.layers[-1].mlp.up_proj.weight.grad.norm() > 0
        assert model.qwen_vl_interface.model.lm_head.weight.grad.norm() > 0
        # Changing only teacher-forced answer IDs must never affect any action, even during training.
        velocity = observed['velocity']
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            changed = model(_batch(model, lengths, answers, offset=32), noise=noise, time=time)
        torch.testing.assert_close(observed['velocity'], velocity, rtol=0, atol=0)
        assert not torch.allclose(out['cot_loss'], changed['cot_loss'])
    return observed


@pytest.mark.skipif(not torch.cuda.is_available(), reason='FlashAttention 2 requires CUDA')
@pytest.mark.parametrize('lengths,answers', [
    ((10, 8, 5), (3, 0, 2)),   # mixed answers, over 10% padding
    ((10, 9, 8), (4, 1, 0)),   # exactly 10%
    ((10, 9, 10), (4, 0, 2)),  # below 10% despite many masked answers
    ((10, 6, 4), (0, 0, 0)),   # action-only batch
])
def test_cot_flash_equivalence(monkeypatch, lengths, answers):
    pytest.importorskip('flash_attn')
    monkeypatch.setattr(pi05, 'GroundingPIInterface', TinyInterface)
    monkeypatch.setattr(pi05.GroundingPIPI05, '_embed_inputs',
                        lambda self, x: self.language_model.embed_tokens(x.input_ids))
    baseline = _run('A', lengths, answers)
    for variant in ('B', 'C'):
        candidate = _run(variant, lengths, answers)
        torch.testing.assert_close(candidate, baseline, rtol=.02, atol=.02)
