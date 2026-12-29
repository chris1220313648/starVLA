"""Offline contracts for GroundingPI packing and action-framework integration."""
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from starVLA.model.modules.vlm.GroundingPI import GroundingPIInterface, expand_image_tokens, _vision_block_forward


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


@pytest.fixture
def pim_cot_config(tmp_path):
    return OmegaConf.create({
        'output_dir': str(tmp_path),
        'framework': {
            'name': 'GroundingPIPI05', 'cot_training_mode': 'pim_multiview_v1',
            'cot_profile': 'language_action', 'cot_loss_weight': .1, 'vlm_attention_mode': 'causal',
            'qwenvl': {'base_vlm': 'unused', 'attn_implementation': 'sdpa'},
            'action_model': {'state_representation': 'continuous_expert_token', 'action_dim': 20,
                             'state_dim': 20, 'action_horizon': 3, 'expert_width': 16, 'expert_mlp_dim': 32},
        },
        'datasets': {'vla_data': {
            'preprocess_pim_multiview': True, 'image_input_mode': 'multi_view', 'per_device_batch_size': 2,
            'CoT_prompt': 'Input: {instruction}', 'num_workers': 0, 'pin_memory': False,
        }},
    })


@pytest.mark.parametrize('profile', ['general', 'bbox', 'bbox_point', 'language_action', 'all',
                                     'camera_pose', 'pose', 'all_camera_pose', 'all_pose'])
def test_pim_cot_profile_contract(pim_cot_config, profile):
    from starVLA.dataloader import build_dataloader
    from starVLA.dataloader.pim_cot import PIM_COT_PROMPTS
    from starVLA.model.modules.vlm.GroundingPI import pim_cot_prompt

    cfg = pim_cot_config
    cfg.framework.cot_profile = profile
    assert pim_cot_prompt(cfg) == PIM_COT_PROMPTS[profile]
    cfg.datasets.vla_data.cot_profile = 'mismatched'
    with pytest.raises(ValueError, match='disagree'):
        build_dataloader(cfg, dataset_py='v00_eef_lerobot')


@pytest.mark.parametrize(('robotwin', 'profile'), [
    (False, 'language_action'), (False, 'camera_pose'), (True, 'language_action'), ('bbox_motion', 'language_action'),
])
def test_pim_multiview_cot_training_and_public_prediction(interface, monkeypatch, pim_cot_config, robotwin, profile):
    import numpy as np
    from PIL import Image
    from transformers import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Model
    from starVLA.dataloader import build_dataloader
    from starVLA.dataloader.pim_cot import PIM_COT_FRAMES, PIM_COT_PROMPTS
    from starVLA.model.framework.VLM4A import GroundingPIPI05 as pi05

    torch.manual_seed(41)
    cfg = pim_cot_config
    cfg.framework.cot_profile = profile
    answer = ('Camera:<538><497><547><681><196><803><320>' if profile == 'camera_pose'
              else '<motion>Right arm: move up 2 cm, open gripper</motion>')
    rows = [dict(lang='pick towel', image=[Image.new('RGB', (112, 56))] * n,
                 image_labels=['head', 'wrist'][:n], state=np.zeros((1, 20)), action=np.zeros((3, 20)),
                 action_mask=np.ones((3, 20), bool), cot_coordinate_frame=PIM_COT_FRAMES[profile], cot=cot)
            for n, cot in [(2, answer), (1, None)]]

    class Dataset(list):
        def save_dataset_statistics(self, path):
            pass

    if robotwin:
        cfg.framework.cot_training_mode = 'robotwin_multiview_v1'
        cfg.framework.cot_prompt = 'Use the first image. World XYZ.\n'
        cfg.framework.cot_profile = cfg.datasets.vla_data.cot_profile = profile = 'groundingpi_extended'
        cfg.datasets.vla_data.dataset_py = 'robotwin_eef_lerobot'
        for i, row in enumerate(rows):
            row.update(lang=f'pick towel {i}', image=row['image'][:1] * 3,
                       image_labels=['head', 'left', 'right'], cot_coordinate_frame='head_xyxy_999_world_tcp_v1')
        if robotwin == 'bbox_motion':
            from starVLA.dataloader.pim_cot import LANGUAGE_ACTION_PROMPT, ROBOTWIN_BBOX_MOTION_FRAME, ROBOTWIN_BOX_PROMPT
            cfg.framework.cot_profile = cfg.datasets.vla_data.cot_profile = profile = 'pim_bbox_motion'
            cfg.framework.action_prompt = LANGUAGE_ACTION_PROMPT
            cfg.framework.cot_prompt = ROBOTWIN_BOX_PROMPT
            for i, row in enumerate(rows):
                box = '<|object_ref_start|>cup<|object_ref_end|><|box_start|><1><2><3><4><|box_end|>\n'
                row.update(cot_has_bbox=i == 0, cot_coordinate_frame=ROBOTWIN_BBOX_MOTION_FRAME,
                           cot=(box if not i else '') + '<motion>Right arm: open gripper</motion>')
        monkeypatch.setattr('examples.simBenchmarks.Robotwin.train_files.robotwin_eef_lerobot_dataset.get_vla_dataset',
                            lambda **_: Dataset(rows))
    else:
        monkeypatch.setattr('starVLA.dataloader.v00_eef_lerobot.get_vla_dataset', lambda **_: Dataset(rows))
    monkeypatch.setattr('transformers.AutoProcessor.from_pretrained', Mock(return_value=interface.processor))
    loader = build_dataloader(cfg, dataset_py='robotwin_eef_lerobot' if robotwin else 'v00_eef_lerobot')
    assert cfg.datasets.vla_data.cot_profile == profile
    batch = next(iter(loader))
    if robotwin:
        rows = [next(row for row in rows if row['lang'] == e['lang']) for e in batch]
        assert any(cfg.framework.cot_prompt in t for t in interface.processor.tokenizer.texts)
    else:
        assert PIM_COT_PROMPTS[profile] in interface.processor.tokenizer.texts[0]
    assert 'image' not in batch[0]

    interface.config = cfg
    interface.model = nn.Module()
    interface.model.device = torch.device('cpu')
    interface.model.model = nn.Module()
    interface.model.model.language_model = Qwen3Model(Qwen3Config(
        hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, vocab_size=256, attention_dropout=0.0))
    interface.model.lm_head = nn.Linear(32, 256, bias=False)
    monkeypatch.setattr(pi05, 'GroundingPIInterface', lambda _: interface)
    model = pi05.GroundingPIPI05(cfg)
    monkeypatch.setattr(model, '_embed_inputs', lambda x: model.language_model.embed_tokens(x.input_ids))
    solutions = [e['cot'] for e in rows]
    for answers in (solutions, None, [None, None]):
        packed = model._prefix_inputs(batch, solutions=answers)
        raw = model._prefix_inputs(rows, solutions=answers)
        assert packed.keys() == raw.keys()
        for k in raw:
            torch.testing.assert_close(packed[k], raw[k])
    noise, time = torch.randn(2, 3, 20), torch.tensor([.3, .7])
    output = model(batch, noise=noise, time=time)
    assert output['cot_samples'] == sum(bool(s) for s in solutions) and output['cot_loss'] > 0
    torch.testing.assert_close(output['total_loss'], output['action_loss'] + .1 * output['cot_loss'])
    output['total_loss'].backward()
    assert interface.model.lm_head.weight.grad.norm() > 0
    assert model.action_model.action_out_proj.weight.grad.norm() > 0

    model.eval()
    monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: True)
    monkeypatch.setattr(torch.distributed, 'all_reduce', Mock(side_effect=AssertionError('uneven validation')))
    without_answers = [dict(e, cot=None) for e in batch]
    with torch.no_grad():
        labelled = model(batch, noise=noise, time=time)
        assert labelled['cot_tokens'] == sum(len(s + '|end|') for s in solutions if s)
        unlabelled = model(without_answers, noise=noise, time=time)
        assert unlabelled['cot_samples'] == unlabelled['cot_loss'] == unlabelled['cot_tokens'] == 0
        torch.testing.assert_close(output['action_loss'], unlabelled['action_loss'])
        expected = model.predict_action(rows, noise=noise, num_inference_steps=1)
        actual = model.predict_action(batch, noise=noise, num_inference_steps=1)
        np.testing.assert_allclose(actual['normalized_actions'], expected['normalized_actions'])
        with pytest.raises(ValueError, match='coordinates'):
            model([dict(e, cot_coordinate_frame='incorrect') for e in batch], noise=noise, time=time)

    public = model._prefix_inputs(rows)
    if robotwin:
        private = model._prefix_inputs(batch, solutions=solutions)
        assert torch.equal(private.input_ids[private.prefix_mask], public.input_ids[public.attention_mask.bool()])
        if robotwin == 'bbox_motion':
            assert all(LANGUAGE_ACTION_PROMPT in t and ROBOTWIN_BOX_PROMPT not in t
                       for t in interface.processor.tokenizer.texts)
            for i, row in enumerate(batch):
                setup = private.input_ids[i][private.cot_context_mask[i]]
                assert ''.join(map(chr, setup.tolist())) == (ROBOTWIN_BOX_PROMPT if row['cot_has_bbox'] else '')
                assert ''.join(chr(v) for v in private.labels[i].tolist() if v != -100) == row['cot'] + '|end|'
            empty = [dict(e, cot_has_bbox=False, cot='<motion>Left arm: open gripper</motion>') for e in batch]
            hidden = model._prefix_inputs(empty, solutions=[e['cot'] for e in empty])
            assert not hidden.cot_context_mask.any()
            with torch.no_grad():
                torch.testing.assert_close(model._cot_velocity(empty, noise, time)[0],
                                           model._cot_velocity(batch, noise, time)[0])
        else:
            assert all('Action: ' in t and 'World XYZ' not in t for t in interface.processor.tokenizer.texts)
        assert (private.labels[private.cot_context_mask] == -100).all()
        with torch.no_grad():
            a, _, _ = model._cot_velocity(batch, noise, time)
            b, _, _ = model._cot_velocity([dict(e, cot='changed') for e in batch], noise, time)
            prefix, mask = model.prepare_prefix(batch)
            c = model.velocity(prefix, mask, noise, time, state=model._continuous_state(batch))
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(a, c)
        return
    interface.processor.tokenizer.pad_token_id = 0
    interface.processor.tokenizer.decode = lambda ids, **kwargs: ''.join(map(chr, ids))
    interface.model.generation_config = SimpleNamespace(eos_token_id=[1, 2])

    def generate(**kwargs):
        assert not kwargs['do_sample'] and not kwargs['synced_gpus'] and kwargs['use_cache']
        assert 'labels' not in kwargs and 'prefix_mask' not in kwargs
        for key, value in public.items():
            torch.testing.assert_close(kwargs[key], value)
        return torch.cat([kwargs['input_ids'], torch.tensor([[65, 2, 0], [60, 49, 62]])], dim=1)

    interface.model.generate = generate
    for items in (batch, without_answers, [dict(e, cot='changed', cot_targets={'secret': True}) for e in batch]):
        assert model.predict_cot(items, max_new_tokens=3) == [
            dict(text='A', truncated=False), dict(text='<1>', truncated=True)]


def test_labels_cover_only_assistant_and_eos(interface):
    output = interface.build_qwenvl_inputs([[1], [2, 3]], ['short', 'long instruction'], ['ACTION', 'OTHER'])
    for row, expected in zip(output['labels'], ['ACTION|end|', 'OTHER|end|']):
        assert ''.join(chr(i) for i in row.tolist() if i != -100) == expected
    assert (output['labels'][output['attention_mask'] == 0] == -100).all()


@pytest.mark.parametrize('cot_mode', ['history_canvas_v1', 'legacy'])
def test_worker_history_matches_raw_inputs(interface, cot_mode):
    from PIL import Image
    from starVLA.model.framework.VLM4A.GroundingPIPI05 import GroundingPIPI05
    from starVLA.model.modules.vlm.GroundingPI import collate_history_images

    processor = interface.processor.image_processor
    processor.side_effect = lambda images, **kw: {
        'pixel_values': torch.tensor([im.getpixel((0, 0)) for im in images]),
        'image_grid_thw': torch.tensor([[1, 2, 2]] * len(images)),
    }
    model = SimpleNamespace(qwen_vl_interface=interface, cot_training_mode=cot_mode, history_frames=4,
                            _prefix_prompts=lambda examples: [e['lang'] for e in examples])
    views = [Image.new('RGB', (320, 384), (i, 0, 0)) for i in range(5)]
    batch = [dict(image=views, lang='move'), dict(image=views[::-1], lang='longer instruction')]
    packed = collate_history_images(batch, image_processor=processor)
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
