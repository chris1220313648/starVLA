"""Offline contracts for GroundingPI packing and action-framework integration."""
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from starVLA.model.modules.vlm.GroundingPI import (
    GroundingPIInterface, _shared_vision_positions, _vision_block_forward, expand_image_tokens,
)


class Tokenizer:
    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def __call__(self, texts, **kwargs):
        self.texts = texts
        ids = [self.encode(text) for text in texts]
        length = max(map(len, ids))
        return dict(input_ids=torch.tensor([[0]*(length-len(row))+row for row in ids]),
                    attention_mask=torch.tensor([[0]*(length-len(row))+[1]*len(row) for row in ids]))


class Processor:
    def __init__(self):
        self.tokenizer = Tokenizer()
        self.image_processor = Mock(merge_size=2)
        self.image_processor.side_effect = lambda images, **kw: {
            'image_grid_thw': torch.tensor([[1, 2, 2*(i+1)] for i in range(len(images))]),
            'pixel_values': torch.zeros(len(images), 3),
        }

    def apply_chat_template(self, messages, add_generation_prompt, **kwargs):
        text = ''
        for message in messages:
            text += message['role'] + ':'
            for content in message['content']:
                text += '<|image_pad|>' if content['type'] == 'image' else content['text']
            text += '|end|'
        return text + ('assistant:' if add_generation_prompt else '')


@pytest.fixture
def interface():
    obj = GroundingPIInterface.__new__(GroundingPIInterface)
    nn.Module.__init__(obj)
    obj.model = Mock(device=torch.device('cpu'))
    obj.processor = Processor()
    obj.config = OmegaConf.create({'datasets': {'vla_data': {}}})
    return obj


def test_expand_image_tokens():
    assert expand_image_tokens('a<|image_pad|>b<|image_pad|>c', [2, 1]).count('<|image_pad|>') == 3
    for counts in ([1], [0, 1], [1, 1, 1]):
        with pytest.raises(ValueError):
            expand_image_tokens('a<|image_pad|>b<|image_pad|>c', counts)


def test_multiview_batch_order_and_padding(interface):
    output = interface.build_qwenvl_inputs([[1], [2, 3]], ['short', 'long instruction'])
    assert [text.count('<|image_pad|>') for text in interface.processor.tokenizer.texts] == [1, 5]
    assert interface.processor.image_processor.call_args.kwargs['images'] == [1, 2, 3]
    assert output['attention_mask'][0, 0] == 0
    assert 'labels' not in output


def test_labels_cover_only_assistant_and_eos(interface):
    output = interface.build_qwenvl_inputs([[1], [2, 3]], ['short', 'long instruction'], ['ACTION', 'OTHER'])
    for row, expected in zip(output['labels'], ['ACTION|end|', 'OTHER|end|']):
        assert ''.join(chr(i) for i in row.tolist() if i != -100) == expected
    assert (output['labels'][output['attention_mask'] == 0] == -100).all()


@pytest.mark.parametrize('cot_mode', ['history_canvas_v1', 'legacy'])
@pytest.mark.parametrize('image_size, layout', [((320, 384), None), ((448, 224), 'libero_primary_wrist_side_by_side')])
def test_worker_history_matches_raw_inputs(interface, cot_mode, image_size, layout):
    from PIL import Image
    from starVLA.model.framework.VLM4A.GroundingPIPI05 import GroundingPIPI05
    from starVLA.model.modules.vlm.GroundingPI import collate_history_images

    processor = interface.processor.image_processor
    processor.side_effect = lambda images, **kw: {
        'pixel_values': torch.tensor([im.getpixel((0, 0)) for im in images]),
        'image_grid_thw': torch.tensor([[1, 2, 2]] * len(images)),
    }
    model = SimpleNamespace(qwen_vl_interface=interface, cot_training_mode=cot_mode, history_frames=4,
                            image_layout=layout,
                            _prefix_prompts=lambda examples: [e['lang'] for e in examples])
    views = [Image.new('RGB', image_size, (i, 0, 0)) for i in range(5)]
    batch = [dict(image=views, lang='move'), dict(image=views[::-1], lang='longer instruction')]
    packed = collate_history_images(batch, image_processor=processor, image_size=image_size)
    for solutions in (None, [None, 'bbox']):
        raw, prepared = (GroundingPIPI05._prefix_inputs(model, rows, solutions) for rows in (batch, packed))
        assert raw.keys() == prepared.keys()
        for key in raw:
            torch.testing.assert_close(raw[key], prepared[key], rtol=0, atol=0)


def test_bad_batch_and_grid_fail(interface):
    with pytest.raises(ValueError):
        interface.build_qwenvl_inputs([[1]], [])
    interface.processor.image_processor.side_effect = None
    interface.processor.image_processor.return_value = {'image_grid_thw': torch.tensor([[1, 1, 3]])}
    with pytest.raises(ValueError, match='divisible'):
        interface.build_qwenvl_inputs([[1]], ['test'])


def test_supervised_forward_keeps_logits(interface):
    interface.forward(labels=torch.tensor([[1, 2]]))
    assert 'logits_to_keep' not in interface.model.call_args.kwargs
    interface.forward(output_hidden_states=True)
    assert interface.model.call_args.kwargs['logits_to_keep'] == 1


def test_registration_and_defaults():
    from starVLA.model.framework.VLM4A._groundingpi_config import grounding_config
    from starVLA.model.tools import FRAMEWORK_REGISTRY
    from starVLA.model.framework.base_framework import _auto_import_framework_modules
    _auto_import_framework_modules()
    for name in ['GroundingPIPI', 'GroundingPIOFT', 'GroundingPIFast']:
        assert name in FRAMEWORK_REGISTRY.list()
        assert FRAMEWORK_REGISTRY[name].__module__ == f"starVLA.model.framework.VLM4A.{name}"
        cfg = grounding_config(None, name)
        assert cfg.framework.qwenvl.backbone == 'groundingpi'
        assert cfg.framework.qwenvl.attn_implementation == 'flash_attention_2'
        assert cfg.framework.qwenvl.vit_gradient_checkpointing is True
        assert cfg.framework.action_model.action_horizon == 16
    cfg = grounding_config({'framework': {'action_model': {'future_action_window_size': 31}}}, 'GroundingPIPI')
    assert cfg.framework.action_model.action_horizon == 32


@pytest.mark.parametrize('enabled', [True, False])
def test_vision_checkpointing_is_independent_of_language_checkpointing(monkeypatch, enabled):
    from starVLA.model.framework.VLM4A._groundingpi_config import grounding_config
    cfg = grounding_config({'framework': {'qwenvl': {
        'attn_implementation': 'sdpa', 'enable_gradient_checkpointing': False,
        'vit_gradient_checkpointing': enabled}}}, 'GroundingPIPI')
    model = nn.Module()
    model.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=4))
    model.model = nn.Module()
    model.model.visual = nn.Module()
    model.model.visual.vision_tower = nn.Module()
    model.model.visual.vision_tower.encoder = nn.Module()
    blocks = nn.ModuleList([nn.Sequential(nn.Linear(4, 4), nn.SiLU())])
    model.model.visual.vision_tower.encoder.blocks = blocks
    model.gradient_checkpointing_enable = Mock()
    load = Mock(return_value=model)
    monkeypatch.setattr('starVLA.model.modules.vlm.GroundingPI.AutoModelForCausalLM.from_pretrained', load)
    monkeypatch.setattr('starVLA.model.modules.vlm.GroundingPI.AutoProcessor.from_pretrained', Mock(return_value=Processor()))
    before = set(model.state_dict())
    iface = GroundingPIInterface(cfg)
    assert load.call_args.kwargs['attn_implementation'] == 'sdpa'
    model.gradient_checkpointing_enable.assert_not_called()
    assert set(model.state_dict()) == before
    calls = []
    blocks[0][0].register_forward_pre_hook(lambda *args: calls.append('linear'))
    # Vision parameters must receive gradients even if image inputs do not.
    blocks[0](torch.ones(2, 4)).square().sum().backward()
    assert len(calls) == (2 if enabled else 1)
    assert blocks[0][0].weight.grad.isfinite().all()
    assert blocks[0][0].weight.grad.abs().sum() > 0
    iface.eval()
    calls.clear()
    blocks[0](torch.ones(2, 4)).square().sum().backward()
    assert len(calls) == 1


def test_vision_checkpoint_preserves_outputs_gradients_and_state_dict():
    torch.manual_seed(4)
    block = nn.Sequential(nn.Linear(4, 8), nn.SiLU(), nn.Dropout(.2), nn.Linear(8, 4))
    state = {name: value.clone() for name, value in block.state_dict().items()}
    x = torch.randn(3, 4, requires_grad=True)
    torch.manual_seed(12)
    expected = block(x)
    expected.square().sum().backward()
    expected_grads = [p.grad.clone() for p in block.parameters()]
    expected_input_grad = x.grad.clone()
    block.zero_grad(set_to_none=True)
    x.grad = None
    block.forward = partial(_vision_block_forward, block, block.forward)
    torch.manual_seed(12)
    actual = block(x)
    actual.square().sum().backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(x.grad, expected_input_grad)
    for parameter, grad in zip(block.parameters(), expected_grads):
        torch.testing.assert_close(parameter.grad, grad)
    block.load_state_dict(state, strict=True)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='requires CUDA'))])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_shared_position_resize_preserves_per_view_gradients(device, dtype, request):
    torch.manual_seed(491)
    if device == 'cuda':
        previous = torch.get_deterministic_debug_mode()
        request.addfinalizer(lambda: torch.set_deterministic_debug_mode(previous))
        torch.set_deterministic_debug_mode('error')
    module = nn.Module()
    module.interpolation_mode = 'bilinear'
    module.num_frames = 4
    module.weight = nn.Parameter(torch.randn(9, 8, 16, dtype=dtype, device=device))
    grids = torch.tensor([[1, 5, 6]] * (24 * 5), device=device)
    x = torch.randn(len(grids) * 5 * 6, 16, dtype=dtype, device=device, requires_grad=True)
    upstream_grad = torch.randn_like(x).float()
    def interpolate(weight, interpolation_mode, shape):
        resized = nn.functional.interpolate(weight.permute(2, 0, 1).unsqueeze(0), size=shape, mode=interpolation_mode)
        return resized.squeeze(0).permute(1, 2, 0).flatten(end_dim=1)

    resize = Mock(wraps=interpolate)

    def native(x, grids):
        return x + torch.cat([resize(module.weight, module.interpolation_mode, (h, w))
                              for _, h, w in grids.tolist()])

    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
        expected = native(x, grids)
        assert resize.call_count == len(grids)
        resize.reset_mock()
        actual = _shared_vision_positions(module, native, resize, x, grids)
        assert resize.call_count == 1
    assert torch.equal(actual, expected)
    args = ((x, module.weight), upstream_grad)
    hook = Mock(return_value=None)
    module.weight.register_hook(hook)
    grad_expected = torch.autograd.grad(expected, *args)
    assert hook.call_count == 1
    grad_actual = torch.autograd.grad(actual, *args)
    assert hook.call_count == 2
    for candidate, reference in zip(grad_actual, grad_expected):
        assert torch.equal(candidate, reference)

    fallback = Mock(return_value=x)
    grids[-1, 2] = 8
    assert _shared_vision_positions(module, fallback, resize, x, grids) is x
    fallback.assert_called_once_with(x, grids)


def test_explicit_backbone_dispatch(monkeypatch):
    from starVLA.model.modules.vlm import get_vlm_model
    factory = Mock(return_value='grounding')
    monkeypatch.setattr('starVLA.model.modules.vlm.GroundingPI.GroundingPIInterface', factory)
    cfg = OmegaConf.create({'framework': {'qwenvl': {'base_vlm': '/weights/renamed', 'backbone': 'groundingpi'}}})
    assert get_vlm_model(cfg) == 'grounding'


def test_tracked_config_keeps_framework_updates():
    from starVLA.model.framework.VLM4A._groundingpi_config import grounding_config
    from starVLA.training.trainer_utils.config_tracker import wrap_config
    original = wrap_config(OmegaConf.create({'framework': {'name': 'GroundingPIPI'}}))
    cfg = grounding_config(original, 'GroundingPIPI')
    assert cfg is original
    cfg.framework.qwenvl.vl_hidden_dim = 2560
    assert original.unwrap().framework.qwenvl.vl_hidden_dim == 2560


def test_fast_ignores_prompt_actions_and_rejects_empty_generation():
    import numpy as np
    from starVLA.model.framework.VLM4A.GroundingPIFast import GroundingPIFast
    model = GroundingPIFast.__new__(GroundingPIFast)
    nn.Module.__init__(model)
    model.config = OmegaConf.create({'framework': {'action_model': {'action_dim': 7}}})
    model.action_horizon = 16
    iface = Mock(_ACTION_TOKEN_MIN=100, _ACTION_TOKEN_MAX=102)
    iface.build_qwenvl_inputs.return_value = {'input_ids': torch.tensor([[100, 10]])}
    iface.generate.return_value = torch.tensor([[100, 10, 101, 102, 0]])
    model.qwen_vl_interface = iface
    decoder = Mock(return_value=np.zeros((1, 16, 7)))
    model.action_model = SimpleNamespace(fast_tokenizer=SimpleNamespace(
        decode=decoder, bpe_tokenizer=SimpleNamespace(decode=lambda ids: 'x' * 112)))
    sample = {'image': [], 'lang': 'test'}
    model.predict_action([sample], do_sample=False, use_ddim=True, num_ddim_steps=10)
    assert iface.generate.call_args.kwargs['do_sample'] is False
    assert 'use_ddim' not in iface.generate.call_args.kwargs
    assert 'num_ddim_steps' not in iface.generate.call_args.kwargs
    assert decoder.call_args.args[0] == [[1, 2]]
    iface.generate.return_value = torch.tensor([[100, 10, 0]])
    with pytest.raises(ValueError, match='no action tokens'):
        model.predict_action([sample])


def test_mixed_missing_assistant_answers(interface):
    output=interface.build_qwenvl_inputs([[1],[2]],['short','long instruction'],['ANSWER',None],allow_missing_solutions=True)
    assert output.labels[1].eq(-100).all()
    assert output.prefix_mask[1].equal(output.attention_mask[1].bool())
    assert output.prefix_mask.equal(output.attention_mask.bool() & output.labels.eq(-100))
    expected='ANSWER|end|'
    assert ''.join(chr(i) for i in output.labels[0].tolist() if i!=-100)==expected
    with pytest.raises(ValueError,match='Missing assistant'):
        interface.build_qwenvl_inputs([[1]],['short'],[None])
    empty=interface.build_qwenvl_inputs([[1]],['short'],[None],allow_missing_solutions=True)
    assert empty.labels.eq(-100).all() and empty.prefix_mask.equal(empty.attention_mask.bool())


def test_history_worker_text_survives_rebatching_and_changed_answers(interface, monkeypatch):
    from PIL import Image
    from starVLA.model.framework.VLM4A.GroundingPIPI05 import GroundingPIPI05
    from starVLA.model.modules.vlm.GroundingPI import collate_history_training, groundingpi_task_prompt

    interface.processor.tokenizer.pad_token_id = 0
    interface.processor.image_processor.side_effect = lambda images, **_: {
        'pixel_values': torch.tensor([im.getpixel((0, 0)) for im in images]),
        'image_grid_thw': torch.tensor([[1, 2, 2]] * len(images)),
    }
    cot_prompt = 'Ground the current view.'
    rows = [{'lang': lang, 'cot': cot, 'image': [Image.new('RGB', (320, 384), (i, 0, 0))] * 5}
            for i, (lang, cot) in enumerate([('pick up', 'box'), ('turn right', None), ('stack the cubes', 'two boxes')])]
    collate = partial(collate_history_training, processor=interface.processor, cot_prompt=cot_prompt,
                      template='{instruction}')
    parts = collate(rows[:2]) + collate(rows[2:])
    rows, parts = rows[::-1], parts[::-1]
    model = SimpleNamespace(qwen_vl_interface=interface, history_frames=4, cot_training_mode='history_canvas_v1',
                            _prefix_prompts=lambda batch: [groundingpi_task_prompt(e['lang']) + cot_prompt for e in batch])
    answers = [e['cot'] for e in rows]
    build = partial(GroundingPIPI05._prefix_inputs, model)
    expected = build(rows, answers)
    with monkeypatch.context() as patch:
        patch.setattr(interface, 'pack_text', Mock(side_effect=AssertionError('retokenized on the training rank')))
        actual = build(parts, answers)
    for key in expected:
        assert torch.equal(actual[key], expected[key])
    for changed_answers in (None, [None, 'replacement box', None]):
        expected, actual = build(rows, changed_answers), build(parts, changed_answers)
        assert expected.keys() == actual.keys()
        assert all(torch.equal(expected[k], actual[k]) for k in expected)
