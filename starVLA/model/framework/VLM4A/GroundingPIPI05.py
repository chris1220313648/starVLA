"""PI05 block attention with a pretrained GroundingPI prefix and an adaRMS expert.

The prefix supplies its native rotated K/V at every layer and cannot see actions.
Legacy prefixes are bidirectional; causal mode preserves native VLM visibility.
The action stream attends bidirectionally to prefix + action K/V. Full training
and cached inference use the same layer operations below.
"""
from functools import partial

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.modeling_flash_attention_utils import _flash_attention_forward
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

from deployment.model_server.tools.image_tools import to_pil_preserve
from starVLA.model.framework.base_framework import baseframework
from starVLA.model.framework.VLM4A._groundingpi_config import grounding_config
from starVLA.model.framework.VLM4A.PI0 import _norm, _gated_residual
from starVLA.model.framework.VLM4A._pim_flash_mask import FlashMaskLayout, JointFlashMasks
from starVLA.model.modules.action_model.OpenPI_ActionHead import GemmaDims, OpenPI05ActionHead
from starVLA.model.modules.vlm.GroundingPI import (
    GroundingPIInterface, PimBatchPrefix, groundingpi_action_prompt, groundingpi_task_prompt, pim_cot_prompt,
    robotwin_aux_prompt, robotwin_setups,
)
from starVLA.model.modules.action_model.fast_ActionHeader import Fast_Action_Tokenizer
from starVLA.model.pim_infra import resolve_infra
from starVLA.model.tools import FRAMEWORK_REGISTRY


def state_prompt(instruction, state, state_dim):
    state = np.asarray(state, dtype=np.float32)
    if state.shape not in ((state_dim,), (1, state_dim)) or not np.isfinite(state).all():
        raise ValueError(f'Expected finite normalized state of shape ({state_dim},) or (1,{state_dim})')
    if np.any(np.abs(state) > 1.00001):
        raise ValueError('PI05 state must be normalized to [-1,1] before tokenization')
    bins = np.digitize(np.clip(state.reshape(-1), -1, 1), np.linspace(-1, 1, 257)[:-1]) - 1
    task = str(instruction).strip().replace('_', ' ').replace('\n', ' ')
    return f'Task: {task}, State: {" ".join(map(str, bins.tolist()))};\nAction: '


class PI05PrefixExpert(baseframework):
    """PI05 block attention and action expert shared by the GroundingPI and Qwen3-VL prefixes."""

    def _init_action_expert(self, cfg, *, kv_only_final_layer):
        self._pi05_infra = resolve_infra(self.config)
        text = self.language_model.config
        dims = GemmaDims(width=int(cfg.get('expert_width', 1024)), depth=text.num_hidden_layers,
                         mlp_dim=int(cfg.get('expert_mlp_dim', 4096)),
                         num_heads=text.num_attention_heads, num_kv_heads=text.num_key_value_heads,
                         head_dim=text.head_dim, vocab_size=1)
        self.action_model = OpenPI05ActionHead(dims, action_dim=self.action_dim,
                                               action_horizon=self.action_horizon, max_state_dim=self.state_dim)
        self.action_model.fp32_action_output = self._pi05_infra.action_out_tf32
        if self.continuous_state:
            self.action_model.state_encoder = nn.Sequential(
                nn.Linear(self.state_dim, dims.width), nn.ReLU(), nn.Linear(dims.width, dims.width))
        self.action_model.gemma_expert.lm_head = nn.Identity()
        if kv_only_final_layer:
            # Only the final layer's K/V feed the action stream.
            last = self.language_model.layers[-1]
            for module in (last.self_attn.q_proj, last.self_attn.q_norm, last.self_attn.o_proj,
                           last.post_attention_layernorm, last.mlp, self.language_model.norm):
                module.requires_grad_(False)
        self.validate_attention_layout()

    def _watch_parameters(self, watched):
        self._watched = watched
        self._gradient_norms = {}
        self._updated = {}
        self._initial_samples = {k: p.detach().flatten()[:256].float().cpu().clone() for k, p in watched.items()}
        for name, parameter in watched.items():
            def record(grad, name=name):
                self._gradient_norms[name] = grad.detach().float().norm()
            parameter.register_hook(record)

    @property
    def language_model(self):
        return self.qwen_vl_interface.model.model.language_model

    def validate_attention_layout(self):
        if len(self.language_model.layers) != len(self.action_model.layers):
            raise ValueError('Prefix and action expert depths must match')
        for prefix, expert in zip(self.language_model.layers, self.action_model.layers):
            for name in ('q_proj', 'k_proj', 'v_proj'):
                if getattr(prefix.self_attn, name).out_features != getattr(expert.self_attn, name).out_features:
                    raise ValueError(f'Prefix/expert {name} attention dimensions do not match')
            if prefix.self_attn.head_dim != expert.self_attn.head_dim:
                raise ValueError('Prefix/expert head dimensions do not match')

    def _qkv(self, layer, hidden, cond, positions, *, prefix, bf16_compute=False):
        normalized, gate = _norm(layer.input_layernorm, hidden, cond)
        attn = layer.self_attn
        shape = (*hidden.shape[:-1], -1, attn.head_dim)
        if bf16_compute:
            q = attn.q_proj(normalized).view(shape)
            k = attn.k_proj(normalized).view(shape)
            v = attn.v_proj(normalized).view(shape)
        else:
            q = attn.q_proj(normalized.to(attn.q_proj.weight.dtype)).view(shape)
            k = attn.k_proj(normalized.to(attn.k_proj.weight.dtype)).view(shape)
            v = attn.v_proj(normalized.to(attn.v_proj.weight.dtype)).view(shape)
        if prefix:
            q, k = attn.q_norm(q), attn.k_norm(k)
        q, k = apply_rotary_pos_emb(q.transpose(1, 2), k.transpose(1, 2),
                                   *self.language_model.rotary_emb(q, positions))
        return q, k, v.transpose(1, 2), gate

    def _attend(self, q, k, v, valid_keys, *, causal=False):
        if isinstance(valid_keys, FlashMaskLayout):
            return valid_keys.attend(q, k, v, causal=causal)
        if (self.vlm_attention_mode == 'causal' and self.attn_implementation == 'flash_attention_2'
                and valid_keys.ndim != 4):
            # Actions use unequal Q/KV lengths. Their queries are the final,
            # unpadded suffix; masked CoT keys are removed by varlen packing.
            if valid_keys.ndim != 2:
                raise ValueError('Flash attention requires a 2D valid-key mask')
            out = _flash_attention_forward(
                q.transpose(1, 2), k.to(q.dtype).transpose(1, 2), v.to(q.dtype).transpose(1, 2),
                attention_mask=valid_keys, query_length=q.shape[2], is_causal=causal,
                dropout=0.0, target_dtype=q.dtype, attn_implementation='flash_attention_2',
            )
            return out.flatten(2)
        attention = valid_keys[:, None, None, :] if valid_keys.ndim == 2 else valid_keys
        if causal:
            attention = attention & torch.ones((q.shape[2], k.shape[2]), dtype=torch.bool, device=q.device).tril()
        groups = q.shape[1] // k.shape[1]
        out = F.scaled_dot_product_attention(q, repeat_kv(k.to(q.dtype), groups),
                                             repeat_kv(v.to(q.dtype), groups),
                                             attn_mask=attention, dropout_p=0.0)
        return out.transpose(1, 2).flatten(2)

    @staticmethod
    def _prefix_mlp_indices(layout, hidden):
        # On H100, reusing the FA2 indices pays off from 10% padding.
        if (isinstance(layout, FlashMaskLayout)
                and 10 * layout.indices_k.numel() <= 9 * hidden.shape[0] * hidden.shape[1]):
            return layout.indices_k
        return None

    @staticmethod
    def _finish(layer, hidden, attended, gate, cond, *, bf16_compute=False, prefix_indices=None):
        if bf16_compute:
            out = layer.self_attn.o_proj(attended)
        else:
            out = layer.self_attn.o_proj(attended.to(layer.self_attn.o_proj.weight.dtype))
        hidden = _gated_residual(hidden, out, gate)
        normalized, gate = _norm(layer.post_attention_layernorm, hidden, cond)
        if bf16_compute:
            out = layer.mlp(normalized)
        elif prefix_indices is not None:
            flat = normalized.to(layer.mlp.up_proj.weight.dtype).flatten(0, 1)
            valid_out = layer.mlp(flat.index_select(0, prefix_indices))
            out = valid_out.new_zeros(flat.shape).index_copy_(0, prefix_indices, valid_out).view_as(normalized)
        else:
            out = layer.mlp(normalized.to(layer.mlp.up_proj.weight.dtype))
        return _gated_residual(hidden, out, gate)

    def _prefix_layer(self, index, prefix, mask, positions):
        if isinstance(mask, JointFlashMasks):
            mask = mask.prefix
        layer = self.language_model.layers[index]
        q, k, v, gate = self._qkv(layer, prefix, None, positions, prefix=True)
        # Last prefix output is unused: actions read the pre-attention K/V.
        if index < len(self.language_model.layers) - 1:
            indices = self._prefix_mlp_indices(mask, prefix) if self._pi05_infra.prefix_mlp_unpad else None
            attended = self._attend(q, k, v, mask, causal=self.vlm_attention_mode == 'causal')
            prefix = self._finish(layer, prefix, attended, gate, None, prefix_indices=indices)
        return prefix, k, v

    def _action_layer(self, index, suffix, cond, positions, prefix_k, prefix_v, mask):
        layer = self.action_model.layers[index]
        # Autocast handles FP32 weights directly. Avoid BF16 -> FP32 -> BF16
        # activations before each linear while retaining the non-AMP path.
        bf16_compute = (self._pi05_infra.action_bf16 and self.training and suffix.is_cuda
                        and torch.is_autocast_enabled("cuda")
                        and torch.get_autocast_dtype("cuda") == torch.bfloat16)
        q, k, v, gate = self._qkv(layer, suffix, cond, positions, prefix=False, bf16_compute=bf16_compute)
        k, v = torch.cat((prefix_k.to(k.dtype), k), dim=2), torch.cat((prefix_v.to(v.dtype), v), dim=2)
        if isinstance(mask, JointFlashMasks):
            valid = mask.action
        elif mask.ndim == 4:
            valid = mask  # Explicit per-query visibility, including the suffix keys.
        else:
            action_mask = torch.ones(suffix.shape[:2], dtype=torch.bool, device=mask.device)
            valid = torch.cat((mask, action_mask), dim=1)
        return self._finish(layer, suffix, self._attend(q, k, v, valid), gate, cond, bf16_compute=bf16_compute)

    def _continuous_state(self, examples):
        if not self.continuous_state:
            return None
        state = np.stack([np.asarray(e['state'], dtype=np.float32).reshape(-1) for e in examples])
        if state.shape != (len(examples), self.state_dim) or not np.isfinite(state).all():
            raise ValueError(f'Expected finite state of shape (B,{self.state_dim})')
        return torch.as_tensor(state, device=next(self.parameters()).device, dtype=torch.float32)

    @torch.no_grad()
    def training_health_check(self):
        for name, parameter in self._watched.items():
            changed = not torch.equal(parameter.detach().flatten()[:256].float().cpu(), self._initial_samples[name])
            self._updated[name] = self._updated.get(name, False) or changed
        norms = {name: float(norm) for name, norm in self._gradient_norms.items()}
        result = {'representative_grad_norms': norms,
                  'representative_parameters_updated': dict(self._updated),
                  'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                  'stop': not all(np.isfinite(v) for v in norms.values())}
        if torch.distributed.is_initialized():
            ranks = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(ranks, result)
            result = dict(result, ranks=ranks)
        return result


class GroundingPIPI05(PI05PrefixExpert):
    def __init__(self, config=None, **kwargs):
        super().__init__()
        self.config = grounding_config(config, 'GroundingPIPI05')
        # Reading these contracts also retains them in accessed-only checkpoint
        # configs, which the policy server uses before constructing the model.
        data_cfg = self.config.datasets.vla_data
        if not data_cfg.get('include_state', True) or not data_cfg.get('normalize_state_on_server', True):
            raise ValueError('GroundingPIPI05 requires state input and server-side state normalization')
        cfg = self.config.framework.action_model
        self.action_dim = int(cfg.get('action_dim', 7))
        self.action_horizon = int(cfg.get('action_horizon', 16))
        self.state_dim = int(cfg.get('state_dim', 8))
        self.num_inference_steps = int(cfg.get('num_inference_steps', 10))
        self.gradient_checkpointing = bool(self.config.framework.qwenvl.enable_gradient_checkpointing)
        self.vlm_attention_mode = str(self.config.framework.get('vlm_attention_mode', 'prefix_bidirectional'))
        if self.vlm_attention_mode not in ('causal', 'prefix_bidirectional'):
            raise ValueError('Unsupported vlm_attention_mode')
        self.attn_implementation = str(self.config.framework.qwenvl.attn_implementation)
        if self.vlm_attention_mode == 'causal' and self.attn_implementation not in ('sdpa', 'flash_attention_2'):
            raise ValueError('Causal PI05 requires sdpa or flash_attention_2')
        self.reuse_pim_attention_mask = bool(self.config.framework.get('reuse_pim_attention_mask', False))
        self.knowledge_insulation = bool(self.config.framework.get("knowledge_insulation", False))
        self.cot_loss_weight = float(self.config.framework.get('cot_loss_weight', 0.0))
        if not np.isfinite(self.cot_loss_weight) or self.cot_loss_weight < 0:
            raise ValueError('cot_loss_weight must be finite and nonnegative')
        if self.cot_loss_weight and self.knowledge_insulation:
            raise ValueError('CoT supervision and knowledge insulation cannot be combined')
        self.cot_training_mode = str(self.config.framework.get('cot_training_mode', 'legacy'))
        # Kept in action-only exports, unlike the private CoT setup and language head.
        self.action_prompt = self.config.framework.get('action_prompt')
        # Existing CoT runs have both standard PIM optimization flags set, but use the A path.
        self.cot_infra_benchmark = self.config.framework.get('cot_infra_benchmark', 'A')
        if self.cot_infra_benchmark not in ('A', 'B', 'C'):
            raise ValueError('framework.cot_infra_benchmark must be A, B or C')
        if self.cot_infra_benchmark != 'A':
            if (self.cot_training_mode != 'pim_multiview_v1' or self.vlm_attention_mode != 'causal'
                    or self.attn_implementation != 'flash_attention_2' or not self.reuse_pim_attention_mask):
                raise ValueError('cot_infra_benchmark B/C require pim_multiview_v1, causal flash_attention_2 '
                                 'and reuse_pim_attention_mask')
            if self.cot_infra_benchmark == 'C' and not resolve_infra(self.config).prefix_mlp_unpad:
                raise ValueError('cot_infra_benchmark C requires enabled infra.prefix_mlp_unpad')
        self.cot_profile = str(self.config.framework.get('cot_profile', 'groundingpi_target_only'))
        if self.cot_training_mode == 'pim_multiview_v1':
            self.cot_prompt = pim_cot_prompt(self.config)
        elif self.cot_training_mode == 'robotwin_multiview_v1':
            self.cot_prompt = robotwin_aux_prompt(self.config)
        else:
            if self.cot_profile not in ('groundingpi_target_only', 'groundingpi_extended'):
                raise ValueError('Unsupported cot_profile')
            if data_cfg.get('cot_profile', self.cot_profile) != self.cot_profile:
                raise ValueError('Dataset and model cot_profile disagree')
            if self.cot_training_mode not in ('legacy', 'shared_canvas_v1', 'history_canvas_v1', 'separate_head_v1'):
                raise ValueError('Unsupported cot_training_mode')
            self.cot_prompt = str(self.config.framework.get('cot_prompt', ''))
        self.history_frames = int(data_cfg.get('history_frames', 0))
        self.config.datasets.vla_data.get('history_stride', 40)
        if self.cot_training_mode in ('shared_canvas_v1', 'history_canvas_v1') and (not self.cot_loss_weight or not self.cot_prompt.strip()):
            raise ValueError('Shared canvas CoT requires a positive loss weight and a prompt')
        self.state_representation = str(cfg.get('state_representation', 'discrete_text'))
        if self.state_representation not in ('discrete_text', 'continuous_expert_token'):
            raise ValueError('Unsupported state_representation')
        self.continuous_state = self.state_representation == 'continuous_expert_token'
        if self.continuous_state:
            # Read serving contracts so accessed-only checkpoints retain them.
            self.observation_image_size = data_cfg.get('obs_image_size', [384, 320])
            self.image_layout = data_cfg.get('image_layout', 'head_top_wrists_bottom')
            self.quaternion_order = data_cfg.get('quaternion_order', 'xyzw')
            if self.quaternion_order not in ('xyzw', 'wxyz'):
                raise ValueError('Unsupported quaternion_order')
        if self.continuous_state and self.knowledge_insulation:
            raise ValueError('Continuous expert state tokens do not yet support knowledge insulation')
        self.qwen_vl_interface = GroundingPIInterface(self.config)
        # Text supervision needs the pretrained vocabulary head.
        if self.knowledge_insulation:
            self.fast_tokenizer = Fast_Action_Tokenizer(cfg.get("fast_tokenizer", "playground/Pretrained_models/fast"))
            self.fast_tokenizer.fast_tokenizer.time_horizon = self.action_horizon
            self.fast_tokenizer.fast_tokenizer.action_dim = self.action_dim
            if self.fast_tokenizer.fast_tokenizer.vocab_size != self.config.framework.qwenvl.action_vocab_size:
                raise ValueError("FAST vocabulary size must match action_vocab_size")
        elif not self.cot_loss_weight:
            self.qwen_vl_interface.model.lm_head = nn.Identity()
        self._watch_parameters(self._init_action_model(cfg))

    def _init_action_model(self, cfg):
        self._init_action_expert(cfg, kv_only_final_layer=not (self.knowledge_insulation or self.cot_loss_weight))
        watched = {'backbone': self.language_model.layers[0].self_attn.k_proj.weight,
                   'expert': self.action_model.layers[0].self_attn.q_proj.weight,
                   'time': self.action_model.time_mlp_in.weight,
                   'decoder': self.action_model.action_out_proj.weight}
        if self.continuous_state:
            watched['state'] = self.action_model.state_encoder[0].weight
        if self.knowledge_insulation or self.cot_training_mode == 'robotwin_multiview_v1':
            watched['lm_head'] = self.qwen_vl_interface.model.lm_head.weight
        return watched

    def _prefix_prompts(self, examples):
        if self.cot_training_mode == 'pim_multiview_v1':
            return [groundingpi_action_prompt(e['lang'], self.cot_prompt) for e in examples]
        prompts = ([groundingpi_action_prompt(e["lang"], self.action_prompt) for e in examples]
                   if self.continuous_state else
                   [state_prompt(e['lang'], e['state'], self.state_dim) for e in examples])
        if self.cot_training_mode in ('shared_canvas_v1', 'history_canvas_v1'):
            prompts = [prompt.removesuffix('Action: ') + self.cot_prompt for prompt in prompts]
        return prompts

    def _prefix_inputs(self, examples, solutions=None):
        if not examples:
            raise ValueError('At least one example is required')
        aux_prompt = None
        if self.cot_training_mode == 'robotwin_multiview_v1':
            aux_prompt = robotwin_setups(examples, solutions, self.action_prompt, self.cot_prompt)
        if "pim_prefix" in examples[0]:
            cot_prompt = self.cot_prompt if self.cot_training_mode == 'pim_multiview_v1' else self.action_prompt
            return PimBatchPrefix.inputs(examples, self.qwen_vl_interface.model.device, solutions=solutions,
                                         interface=self.qwen_vl_interface, cot_prompt=cot_prompt, aux_prompt=aux_prompt)
        kwargs = dict(solutions=solutions, allow_missing_solutions=True) if solutions is not None else {}
        if 'pixel_values' in examples[0]:
            grids = [e['image_grid_thw'] for e in examples]
            if (self.history_frames != 4 and self.cot_training_mode != 'history_canvas_v1') or any(len(grid) != 5 for grid in grids):
                raise ValueError('Preprocessed history inputs require five views per example')
            image_inputs = dict(pixel_values=torch.cat([e['pixel_values'] for e in examples]),
                                image_grid_thw=torch.tensor([row for grid in grids for row in grid]))
            prompts = self._prefix_prompts(examples)
            if solutions is not None and len(solutions) == len(examples):
                encoded = [e.get('history_text') for e in examples]
                if all(row is not None and row[0] == prompt and row[1] == answer
                       for row, prompt, answer in zip(encoded, prompts, solutions)):
                    kwargs['worker_text'] = [row[2] for row in encoded]
            return self.qwen_vl_interface.build_inputs_from_patches(
                image_inputs, [len(grid) for grid in grids], prompts, **kwargs
            )
        if any(not e['image'] for e in examples):
            raise ValueError('Each example requires images')
        images = to_pil_preserve([e['image'] for e in examples])
        if aux_prompt:
            if any(len(views) != 3 for views in images):
                raise ValueError('RoboTwin auxiliary CoT requires three views')
            kwargs['aux_prompt'] = aux_prompt
        if self.history_frames or self.cot_training_mode in ('shared_canvas_v1', 'history_canvas_v1'):
            count = 5 if self.history_frames or self.cot_training_mode == 'history_canvas_v1' else 1
            if any(len(views) != count or any(im.size != (320, 384) for im in views) for views in images):
                raise ValueError(f'Canvas input requires {count} 320x384 composites per sample')
        elif self.cot_training_mode == 'separate_head_v1':
            if any(len(views) != 3 or any(image.size != (320, 240) for image in views) for views in images):
                raise ValueError('Separate-view CoT requires three 320x240 images per sample')
        if any(e.get('image_labels') for e in examples):
            # Labeled multi-view input: '# <view>' precedes each image of the sample.
            kwargs['view_labels'] = [e['image_labels'] for e in examples]
        return self.qwen_vl_interface.build_qwenvl_inputs(images, self._prefix_prompts(examples), **kwargs)

    def prepare_prefix(self, examples):
        inputs = self._prefix_inputs(examples)
        return self._embed_inputs(inputs), inputs.attention_mask.bool()

    def _embed_inputs(self, inputs):
        core = self.qwen_vl_interface.model.model
        embeddings = core.get_input_embeddings()(inputs.input_ids)
        features = torch.cat(core.get_image_features(inputs.pixel_values, inputs.image_grid_thw), dim=0)
        features = features.to(embeddings)
        image_mask, _ = core.get_placeholder_mask(inputs.input_ids, embeddings, image_features=features)
        return embeddings.masked_scatter(image_mask, features)

    def _joint_layer(self, index, prefix, suffix, cond, mask, prefix_pos, action_pos):
        prefix, k, v = self._prefix_layer(index, prefix, mask, prefix_pos)
        suffix = self._action_layer(index, suffix, cond, action_pos, k, v, mask)
        return prefix, suffix

    def _positions(self, mask):
        prefix = (mask.long().cumsum(-1) - 1).clamp_min(0)
        action = mask.sum(-1)[:, None] + torch.arange(self.action_horizon + int(self.continuous_state), device=mask.device)[None]
        return prefix, action

    def velocity(self, prefix, mask, noisy_actions, time, cache=None, state=None):
        suffix, _, _, cond = self.action_model.embed_action_suffix(state, noisy_actions, time)
        prefix_pos, action_pos = self._positions(mask)
        if (self.reuse_pim_attention_mask and self.training and cache is None
                and self.vlm_attention_mode == 'causal' and self.attn_implementation == 'flash_attention_2'
                and mask.ndim == 2 and mask.dtype == torch.bool and suffix.shape[1] > 0):
            mask = JointFlashMasks.from_batch(mask, suffix.shape[1])
        for index in range(len(self.action_model.layers)):
            if cache is not None:
                if self.training and self.gradient_checkpointing:
                    suffix = checkpoint(partial(self._action_layer, index), suffix, cond, action_pos, *cache[index], mask, use_reentrant=False)
                else:
                    suffix = self._action_layer(index, suffix, cond, action_pos, *cache[index], mask)
            elif self.training and self.gradient_checkpointing:
                prefix, suffix = checkpoint(partial(self._joint_layer, index), prefix, suffix, cond,
                                             mask, prefix_pos, action_pos, use_reentrant=False)
            else:
                prefix, suffix = self._joint_layer(index, prefix, suffix, cond, mask, prefix_pos, action_pos)
        suffix, _ = _norm(self.action_model.norm, suffix, cond)
        return self.action_model.decode_action_velocity(suffix)

    def prefix_cache(self, prefix, mask):
        positions, _ = self._positions(mask)
        cache = []
        for index in range(len(self.language_model.layers)):
            prefix, k, v = self._prefix_layer(index, prefix, mask, positions)
            cache.append((k, v))
        return tuple(cache)

    def _ki_layer(self, index, hidden, attention, positions, prefix_indices=None):
        layer = self.language_model.layers[index]
        q, k, v, gate = self._qkv(layer, hidden, None, positions, prefix=True)
        attended = self._attend(q, k, v, attention, causal=self.vlm_attention_mode == 'causal')
        hidden = self._finish(layer, hidden, attended, gate, None, prefix_indices=prefix_indices)
        return hidden, k, v

    def ki_attention(self, mask, labels):
        prefix = mask & labels.eq(-100)
        if self.vlm_attention_mode == 'causal':
            return mask, prefix
        length = mask.shape[1]
        causal = torch.arange(length, device=mask.device)[None, :] <= torch.arange(length, device=mask.device)[:, None]
        # Prefix is bidirectional; teacher-forced answers can never enter prefix.
        allowed = prefix[:, None, :] | (~prefix[:, :, None] & causal[None])
        return allowed[:, None] & mask[:, None, None, :], prefix

    def _fast_ce(self, hidden, labels, normalized=False, allow_empty=False):
        targets = labels[:, 1:]
        valid = targets.ne(-100)
        hidden = hidden[:, :-1][valid]
        if not normalized:
            hidden = self.language_model.norm(hidden)
        targets = targets[valid]
        head = self.qwen_vl_interface.model.lm_head
        if targets.numel() == 0:
            if not allow_empty:
                raise ValueError('Empty assistant supervision')
            # Keep the text-only parameters in the graph on unlabelled ranks.
            return hidden.float().sum() * 0 + head.weight.reshape(-1)[0].float() * 0
        def chunk_loss(h, y):
            return F.cross_entropy(head(h.to(head.weight.dtype)).float(), y, reduction='sum')
        loss = hidden.new_zeros((), dtype=torch.float32)
        for h, y in zip(hidden.split(128), targets.split(128)):
            loss = loss + checkpoint(chunk_loss, h, y, use_reentrant=False)
        return loss / targets.numel()

    def ki_forward(self, examples, actions, noise=None, time=None):
        ids = self.fast_tokenizer.encoder_action2fastoken(actions.detach().cpu().numpy())
        vocab = int(self.config.framework.qwenvl.action_vocab_size)
        if any(not seq or any(int(i) < 0 or int(i) >= vocab for i in seq) for seq in ids):
            raise ValueError('Invalid FAST action tokens')
        solutions = [''.join(f'<robot_action_{int(i)}>' for i in seq) for seq in ids]
        prompts = [state_prompt(e['lang'], e['state'], self.state_dim) for e in examples]
        inputs = self.qwen_vl_interface.build_qwenvl_inputs(
            to_pil_preserve([e['image'] for e in examples]), prompts, solutions=solutions)
        hidden = self._embed_inputs(inputs)
        mask, labels = inputs.attention_mask.bool(), inputs.labels
        attention, prefix_mask = self.ki_attention(mask, labels)
        positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
        cache = []
        for index in range(len(self.language_model.layers)):
            if self.training and self.gradient_checkpointing:
                hidden, k, v = checkpoint(partial(self._ki_layer, index), hidden, attention, positions, use_reentrant=False)
            else:
                hidden, k, v = self._ki_layer(index, hidden, attention, positions)
            # KI boundary: continuous actions receive conditioning, never gradients.
            cache.append((k.detach(), v.detach()))
        fast_loss = self._fast_ce(hidden, labels)
        noisy, target, _, time = self.action_model.prepare_flow_targets(actions, noise, time)
        velocity = self.velocity(None, prefix_mask, noisy, time, cache=cache)
        fm_loss = F.mse_loss(velocity.float(), target.float())
        return {'action_loss': fm_loss, 'fast_token_loss': fast_loss, 'total_loss': fm_loss + fast_loss}

    def _cot_joint_layer(self, index, hidden, suffix, cond, attention, prefix_mask, text_pos, action_pos,
                         prefix_indices=None):
        hidden, k, v = self._ki_layer(index, hidden, attention, text_pos, prefix_indices)
        # Actions only read public-prefix K/V; teacher-forced answers stay masked.
        suffix = self._action_layer(index, suffix, cond, action_pos, k, v, prefix_mask)
        return hidden, suffix

    def _cot_loss(self, hidden, labels, examples):
        ce = self._fast_ce(hidden, labels, allow_empty=True)
        tokens = labels[:, 1:].ne(-100).sum().to(dtype=torch.float32)
        total_tokens = tokens.detach().clone()
        samples = tokens.new_tensor(sum(bool(e.get('cot')) for e in examples))
        world = 1
        # PIM validation shards may have different batch counts on different ranks.
        if self.training and torch.distributed.is_initialized():
            torch.distributed.all_reduce(total_tokens)
            torch.distributed.all_reduce(samples)
            world = torch.distributed.get_world_size()
        # DDP averages gradients; scale local sums to a global token mean.
        local_loss = ce * tokens * world / total_tokens.clamp_min(1)
        if world > 1:
            reported = local_loss.detach().clone()
            torch.distributed.all_reduce(reported)
            local_loss = local_loss + (reported / world - local_loss.detach())
        return local_loss, samples

    def _cot_velocity(self, examples, noisy, time, *, metrics=None):
        if self.cot_infra_benchmark != 'A' and not self.training:
            raise ValueError('cot_infra_benchmark B/C require training mode')
        if self.cot_training_mode == 'pim_multiview_v1':
            from starVLA.dataloader.pim_cot import PIM_COT_FRAMES

            coordinate_frame = PIM_COT_FRAMES[self.cot_profile]
        elif self.cot_training_mode == 'robotwin_multiview_v1':
            from starVLA.dataloader.pim_cot import ROBOTWIN_BBOX_MOTION_FRAME
            coordinate_frame = (ROBOTWIN_BBOX_MOTION_FRAME if self.cot_profile == 'pim_bbox_motion'
                                else 'head_xyxy_999_world_tcp_v1')
        elif self.cot_training_mode in ('shared_canvas_v1', 'history_canvas_v1'):
            coordinate_frame = 'composite_320x384_v1'
        elif self.cot_training_mode == 'separate_head_v1':
            coordinate_frame = 'head_camera_320x240_v1'
        else:
            raise ValueError('CoT training requires an explicit coordinate-aware mode')
        if any(e.get('cot') and e.get('cot_coordinate_frame') != coordinate_frame for e in examples):
            raise ValueError(f'CoT labels must use {coordinate_frame} coordinates')
        inputs = self._prefix_inputs(examples, solutions=[e.get('cot') for e in examples])
        hidden = self._embed_inputs(inputs)
        mask, prefix_mask = inputs.attention_mask.bool(), inputs.prefix_mask.bool()
        attention, _ = self.ki_attention(mask, inputs.labels)
        # For missing answers all real tokens belong to the public prefix.
        expected_prefix = mask & inputs.labels.eq(-100)
        if self.cot_training_mode == 'robotwin_multiview_v1':
            expected_prefix &= ~inputs.cot_context_mask
        if not torch.equal(prefix_mask, expected_prefix):
            raise ValueError('Assistant boundary and public prefix disagree')
        text_pos = (mask.long().cumsum(-1) - 1).clamp_min(0)
        _, action_pos = self._positions(prefix_mask)
        suffix, _, _, cond = self.action_model.embed_action_suffix(self._continuous_state(examples), noisy, time)
        indices = None
        if self.cot_infra_benchmark != 'A':
            # Keep the complete answer for the vocabulary head. Only the public prefix feeds actions.
            masks = JointFlashMasks.from_batch(prefix_mask, suffix.shape[1], text_mask=attention)
            attention, prefix_mask = masks.prefix, masks
            if self.cot_infra_benchmark == 'C':
                indices = self._prefix_mlp_indices(attention, hidden)
        # These per-batch decisions are outside the checkpointed layers and use only tensor metadata.
        self.cot_infra_stats = dict(mask_reuse=isinstance(attention, FlashMaskLayout), mlp_unpad=indices is not None)
        for index in range(len(self.language_model.layers)):
            args = (hidden, suffix, cond, attention, prefix_mask, text_pos, action_pos, indices)
            if self.training and self.gradient_checkpointing:
                hidden, suffix = checkpoint(partial(self._cot_joint_layer, index), *args, use_reentrant=False)
            else:
                hidden, suffix = self._cot_joint_layer(index, *args)
        suffix, _ = _norm(self.action_model.norm, suffix, cond)
        velocity = self.action_model.decode_action_velocity(suffix)
        cot_loss, count = self._cot_loss(hidden, inputs.labels, examples)
        if metrics is not None:
            metrics['cot_tokens'] = inputs.labels[:, 1:].ne(-100).sum()
        return velocity, cot_loss, count

    def forward(self, examples, noise=None, time=None, **kwargs):
        actions = np.stack([e['action'] for e in examples])
        expected = (len(examples), self.action_horizon, self.action_dim)
        if actions.shape != expected or not np.isfinite(actions).all():
            raise ValueError(f'Expected finite actions with shape {expected}')
        actions = torch.as_tensor(actions, device=next(self.parameters()).device, dtype=torch.float32)
        if self.knowledge_insulation:
            return self.ki_forward(examples, actions, noise, time)
        noisy, target, _, time = self.action_model.prepare_flow_targets(actions, noise, time)
        output = {}
        if self.cot_loss_weight:
            velocity, cot_loss, cot_samples = self._cot_velocity(
                examples, noisy, time, metrics=None if self.training else output)
        else:
            prefix, mask = self.prepare_prefix(examples)
            velocity = self.velocity(prefix, mask, noisy, time, state=self._continuous_state(examples))
        if self.continuous_state:
            valid = torch.as_tensor(np.stack([e['action_mask'] for e in examples]), device=actions.device, dtype=torch.bool)
            # (B,H) masks whole steps; (B,H,D) also masks per-dimension targets such as absent arms.
            if valid.shape not in (actions.shape[:2], actions.shape) or not valid.any():
                raise ValueError('Expected a nonempty action_mask of shape (B,H) or (B,H,D)')
            loss = F.mse_loss(velocity.float()[valid], target.float()[valid])
        else:
            loss = F.mse_loss(velocity.float(), target.float())
        output['action_loss'] = loss
        if self.cot_loss_weight:
            output.update(cot_loss=cot_loss, cot_samples=cot_samples,
                          total_loss=loss + self.cot_loss_weight * cot_loss)
        return output

    @torch.inference_mode()
    def predict_cot(self, examples, *, max_new_tokens=512):
        """Greedy decoding from public image and task tokens only, including for prepacked batches."""
        if self.training or self.cot_training_mode != 'pim_multiview_v1':
            raise ValueError('PIM CoT generation requires pim_multiview_v1 in eval mode')
        if type(max_new_tokens) is not int or max_new_tokens <= 0:
            raise ValueError('max_new_tokens must be a positive integer')
        interface = self.qwen_vl_interface
        inputs = self._prefix_inputs(examples)
        if 'labels' in inputs or 'prefix_mask' in inputs:
            raise ValueError('CoT generation requires an answer-free prefix')
        tokenizer = interface.processor.tokenizer
        generated = interface.generate(**inputs, do_sample=False, num_beams=1, use_cache=True,
                                       synced_gpus=False, max_new_tokens=max_new_tokens,
                                       pad_token_id=tokenizer.pad_token_id, return_dict_in_generate=False)
        eos = interface.model.generation_config.eos_token_id
        stops = set(eos if isinstance(eos, (tuple, list)) else [eos])
        stops.add(tokenizer.pad_token_id)
        rows = generated[:, inputs['input_ids'].shape[1]:].tolist()
        result = []
        for ids in rows:
            end = next((i for i, token in enumerate(ids) if token in stops), len(ids))
            # The grounding delimiters are themselves special tokens.
            text = tokenizer.decode(ids[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            result.append(dict(text=text, truncated=end == len(ids) and len(ids) >= max_new_tokens))
        return result

    @torch.no_grad()
    def predict_action(self, examples, noise=None, num_inference_steps=None, **kwargs):
        steps = self.num_inference_steps if num_inference_steps is None else int(num_inference_steps)
        if steps < 1:
            raise ValueError('num_inference_steps must be positive')
        device = next(self.parameters()).device
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            prefix, mask = self.prepare_prefix(examples)
            cache = self.prefix_cache(prefix, mask)
            state = self._continuous_state(examples)
            shape = (len(examples), self.action_horizon, self.action_dim)
            actions = torch.randn(shape, device=device) if noise is None else torch.as_tensor(noise, device=device, dtype=torch.float32).clone()
            if actions.shape != shape or not torch.isfinite(actions).all():
                raise ValueError(f'Expected finite noise with shape {shape}')
            for step in range(steps):
                time = torch.full((len(examples),), 1 - step / steps, device=device, dtype=torch.float32)
                actions = actions - self.velocity(None, mask, actions, time, cache=cache, state=state).float() / steps
        return {'normalized_actions': actions.float().cpu().numpy()}


@FRAMEWORK_REGISTRY.register('GroundingPIPI05')
def build_groundingpi_pi05(config):
    if config.framework.get('action_model', {}).get('ode_field'):
        from ._pim_ode import PimODEPolicy
        return PimODEPolicy(config)
    return GroundingPIPI05(config)
