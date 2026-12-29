"""PI05 block attention with a pretrained Qwen3-VL prefix and an adaRMS expert.

Port of GroundingPIPI05 to the Qwen3-VL backbone. The prefix supplies its
native rotated K/V at every layer and cannot see actions; the action stream
attends bidirectionally to prefix + action K/V. Two pretrained mechanisms that
the GroundingPI prefix does not have are reproduced here, because this
framework runs the text layers itself instead of calling the backbone forward:

  - deepstack: the vision tower's intermediate features are added to the hidden
    states of the first ``len(deepstack_visual_indexes)`` text layers, at the
    image-token positions only.
  - interleaved 3D MRoPE: image tokens carry (t, h, w) positions, so prefix
    positions come from the backbone's own ``get_rope_index``; the action tokens
    continue the text position line right after the prefix.

Only the standard continuous-state PIM multiview path is supported: no
knowledge insulation, no CoT supervision, no history frames, no FAST tokens.
"""
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from deployment.model_server.tools.image_tools import to_pil_preserve
from starVLA.model.framework.VLM4A.GroundingPIPI05 import PI05PrefixExpert
from starVLA.model.framework.VLM4A._qwen3vl_config import qwen3vl_config
from starVLA.model.framework.VLM4A.PI0 import _norm
from starVLA.model.framework.VLM4A._pim_flash_mask import JointFlashMasks
from starVLA.model.modules.vlm.GroundingPI import PimBatchPrefix
from starVLA.model.modules.vlm.QWen3VL import Qwen3VLPIMInterface, action_prompt
from starVLA.model.tools import FRAMEWORK_REGISTRY


@dataclass
class Qwen3VLPrefix:
    """One prepared prefix batch: embeddings plus everything its layers need."""
    embeddings: torch.Tensor
    mask: torch.Tensor        # (B, L) bool, left padded
    positions: torch.Tensor   # (3, B, L) long, interleaved MRoPE (t, h, w)
    visual_mask: torch.Tensor  # (B, L) bool, image-token positions
    deepstack: tuple          # one (num_image_tokens, width) tensor per injected layer


@FRAMEWORK_REGISTRY.register('Qwen3VLPI05')
class Qwen3VLPI05(PI05PrefixExpert):
    def __init__(self, config=None, **kwargs):
        super().__init__()
        self.config = qwen3vl_config(config, 'Qwen3VLPI05')
        # Reading these contracts also retains them in accessed-only checkpoint
        # configs, which the policy server uses before constructing the model.
        data_cfg = self.config.datasets.vla_data
        if not data_cfg.get('include_state', True) or not data_cfg.get('normalize_state_on_server', True):
            raise ValueError('Qwen3VLPI05 requires state input and server-side state normalization')
        cfg = self.config.framework.action_model
        self.action_dim = int(cfg.get('action_dim', 7))
        self.action_horizon = int(cfg.get('action_horizon', 16))
        self.state_dim = int(cfg.get('state_dim', 8))
        self.num_inference_steps = int(cfg.get('num_inference_steps', 10))
        # This is action history, independent of the number of input images.
        self.delta_flow_noise_std = data_cfg.get('delta_flow_noise_std')
        if self.delta_flow_noise_std is not None:
            self.delta_flow_noise_std = float(self.delta_flow_noise_std)
            if not np.isfinite(self.delta_flow_noise_std) or self.delta_flow_noise_std < 0:
                raise ValueError('delta_flow_noise_std must be finite and nonnegative')
            horizon = int(data_cfg.get('action_horizon', self.action_horizon))
            if horizon != self.action_horizon:
                raise ValueError('Delta flow requires matching action and history horizons')
        self.gradient_checkpointing = bool(self.config.framework.qwenvl.enable_gradient_checkpointing)
        self.vlm_attention_mode = str(self.config.framework.get('vlm_attention_mode', 'causal'))
        if self.vlm_attention_mode not in ('causal', 'prefix_bidirectional'):
            raise ValueError('Unsupported vlm_attention_mode')
        self.attn_implementation = str(self.config.framework.qwenvl.attn_implementation)
        if self.vlm_attention_mode == 'causal' and self.attn_implementation not in ('sdpa', 'flash_attention_2'):
            raise ValueError('Causal PI05 requires sdpa or flash_attention_2')
        self.reuse_pim_attention_mask = bool(self.config.framework.get('reuse_pim_attention_mask', False))
        # This port covers the standard continuous-state PIM path only. The text
        # supervision variants of GroundingPIPI05 are rejected rather than
        # silently trained with an untested prefix.
        for key, default in (('knowledge_insulation', False), ('cot_loss_weight', 0.0)):
            if self.config.framework.get(key, default):
                raise ValueError(f'Qwen3VLPI05 does not support {key}')
        if str(self.config.framework.get('cot_training_mode', 'legacy')) != 'legacy':
            raise ValueError('Qwen3VLPI05 does not support CoT training modes')
        if int(data_cfg.get('history_frames', 0)):
            raise ValueError('Qwen3VLPI05 does not support history frames')
        self.state_representation = str(cfg.get('state_representation', 'continuous_expert_token'))
        if self.state_representation != 'continuous_expert_token':
            raise ValueError('Qwen3VLPI05 requires state_representation: continuous_expert_token')
        self.continuous_state = True
        # Read serving contracts so accessed-only checkpoints retain them.
        self.observation_image_size = data_cfg.get('obs_image_size', [384, 320])
        self.image_layout = data_cfg.get('image_layout', 'picture_n_views_head_left_right')
        self.quaternion_order = data_cfg.get('quaternion_order', 'xyzw')
        if self.quaternion_order not in ('xyzw', 'wxyz'):
            raise ValueError('Unsupported quaternion_order')
        self.qwen_vl_interface = Qwen3VLPIMInterface(self.config)
        self._init_action_expert(cfg, kv_only_final_layer=True)
        watched = {'backbone': self.language_model.layers[0].self_attn.k_proj.weight,
                   'vision': self.visual.blocks[0].attn.qkv.weight,
                   'expert': self.action_model.layers[0].self_attn.q_proj.weight,
                   'time': self.action_model.time_mlp_in.weight,
                   'decoder': self.action_model.action_out_proj.weight,
                   'state': self.action_model.state_encoder[0].weight}
        self._watch_parameters(watched)

    @property
    def visual(self):
        return self.qwen_vl_interface.model.model.visual

    def validate_attention_layout(self):
        super().validate_attention_layout()
        injected = len(self.visual.deepstack_visual_indexes)
        if injected > len(self.language_model.layers) - 1:
            raise ValueError('Deepstack injects into more layers than the prefix has')

    def _prefix_inputs(self, examples):
        if not examples:
            raise ValueError('At least one example is required')
        if 'pim_prefix' in examples[0]:
            return PimBatchPrefix.inputs(examples, self.qwen_vl_interface.model.device)
        if any(not e['image'] for e in examples):
            raise ValueError('Each example requires images')
        images = to_pil_preserve([e['image'] for e in examples])
        prompts = [action_prompt(e['lang']) for e in examples]
        labels = [e['image_labels'] for e in examples] if any(e.get('image_labels') for e in examples) else None
        return self.qwen_vl_interface.build_qwenvl_inputs(images, prompts, view_labels=labels)

    def prepare_prefix(self, examples):
        inputs = self._prefix_inputs(examples)
        embeddings, visual_mask, deepstack = self._embed_inputs(inputs)
        return Qwen3VLPrefix(embeddings=embeddings, mask=inputs.attention_mask.bool(),
                             positions=self._prefix_positions(inputs), visual_mask=visual_mask,
                             deepstack=deepstack)

    def _embed_inputs(self, inputs):
        """Scatter image features into the text embeddings, keeping deepstack features."""
        core = self.qwen_vl_interface.model.model
        embeddings = core.get_input_embeddings()(inputs.input_ids)
        vision = core.get_image_features(inputs.pixel_values, inputs.image_grid_thw, return_dict=True)
        features = torch.cat(vision.pooler_output, dim=0).to(embeddings)
        image_mask, _ = core.get_placeholder_mask(inputs.input_ids, embeddings, image_features=features)
        embeddings = embeddings.masked_scatter(image_mask, features)
        deepstack = tuple(feature.to(embeddings.dtype) for feature in vision.deepstack_features)
        return embeddings, image_mask[..., 0], deepstack

    def _prefix_positions(self, inputs):
        """Native interleaved MRoPE positions: image tokens are placed in 2D."""
        core = self.qwen_vl_interface.model.model
        image_token = int(self.qwen_vl_interface.model.config.image_token_id)
        token_types = inputs.input_ids.eq(image_token).to(dtype=torch.int32)
        positions, _ = core.get_rope_index(inputs.input_ids, token_types,
                                           image_grid_thw=inputs.image_grid_thw,
                                           attention_mask=inputs.attention_mask)
        return positions

    def _positions(self, prefix):
        """Action tokens continue the prefix's text position line, per sample."""
        length = self.action_horizon + 1
        start = prefix.positions.amax(dim=(0, 2)) + 1
        offsets = torch.arange(length, device=start.device, dtype=start.dtype)
        return prefix.positions, (start[:, None] + offsets[None, :])[None].expand(3, -1, -1)

    def _prefix_layer(self, index, prefix, mask, positions, visual_mask=None, deepstack=None):
        prefix, k, v = super()._prefix_layer(index, prefix, mask, positions)
        if deepstack is not None:
            prefix = self.language_model._deepstack_process(prefix, visual_mask, deepstack)
        return prefix, k, v

    def _joint_layer(self, index, prefix, suffix, cond, mask, prefix_pos, action_pos, visual_mask, deepstack):
        prefix, k, v = self._prefix_layer(index, prefix, mask, prefix_pos, visual_mask, deepstack)
        suffix = self._action_layer(index, suffix, cond, action_pos, k, v, mask)
        return prefix, suffix

    @staticmethod
    def _stage(deepstack, index):
        return deepstack[index] if deepstack is not None and index < len(deepstack) else None

    def velocity(self, prefix, noisy_actions, time, cache=None, state=None):
        suffix, _, _, cond = self.action_model.embed_action_suffix(state, noisy_actions, time)
        prefix_pos, action_pos = self._positions(prefix)
        mask, hidden, deepstack = prefix.mask, prefix.embeddings, prefix.deepstack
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
                hidden, suffix = checkpoint(partial(self._joint_layer, index), hidden, suffix, cond,
                                             mask, prefix_pos, action_pos, prefix.visual_mask,
                                             self._stage(deepstack, index), use_reentrant=False)
            else:
                hidden, suffix = self._joint_layer(index, hidden, suffix, cond, mask, prefix_pos, action_pos,
                                                   prefix.visual_mask, self._stage(deepstack, index))
        suffix, _ = _norm(self.action_model.norm, suffix, cond)
        return self.action_model.decode_action_velocity(suffix)

    def prefix_cache(self, prefix):
        hidden, cache = prefix.embeddings, []
        for index in range(len(self.language_model.layers)):
            hidden, k, v = self._prefix_layer(index, hidden, prefix.mask, prefix.positions, prefix.visual_mask,
                                              self._stage(prefix.deepstack, index))
            cache.append((k, v))
        return tuple(cache)

    def _delta_flow_source(self, examples, noise, device):
        """Build the t=1 source from normalized history, independent of the action layout."""
        shape = (len(examples), self.action_horizon, self.action_dim)
        fields = ('past_actions', 'action_present', 'action_noise_mask')
        if any(key not in e for e in examples for key in fields):
            raise ValueError(f'Delta flow requires {fields} for every example')
        history, present, perturb = (np.stack([e[key] for e in examples]) for key in fields)
        if history.shape != shape or not np.isfinite(history).all():
            raise ValueError(f'Expected finite past_actions with shape {shape}')
        for mask in (present, perturb):
            if mask.shape != (len(examples), self.action_dim) or mask.dtype != np.bool_:
                raise ValueError('Expected boolean action masks with shape (batch, action_dim)')
        if not present.any(axis=1).all() or (perturb & ~present).any():
            raise ValueError('Noise may only be applied to valid action dimensions')
        history = torch.as_tensor(history, device=device, dtype=torch.float32)
        absent = torch.as_tensor(~present[:, None], device=device)
        perturb = torch.as_tensor(perturb[:, None], device=device)
        eps = (self.action_model.sample_action_noise(shape, device) if noise is None else
               torch.as_tensor(noise, device=device, dtype=torch.float32))
        if eps.shape != shape:
            raise ValueError(f'Expected delta flow noise with shape {shape}')
        source = torch.where(perturb, history + self.delta_flow_noise_std * eps, history)
        return source.masked_fill_(absent, 0), absent

    def forward(self, examples, noise=None, time=None, **kwargs):
        actions = np.stack([e['action'] for e in examples])
        expected = (len(examples), self.action_horizon, self.action_dim)
        if actions.shape != expected or not np.isfinite(actions).all():
            raise ValueError(f'Expected finite actions with shape {expected}')
        actions = torch.as_tensor(actions, device=next(self.parameters()).device, dtype=torch.float32)
        if self.delta_flow_noise_std is not None:
            noise, _ = self._delta_flow_source(examples, noise, actions.device)
        noisy, target, _, time = self.action_model.prepare_flow_targets(actions, noise, time)
        prefix = self.prepare_prefix(examples)
        velocity = self.velocity(prefix, noisy, time, state=self._continuous_state(examples))
        valid = torch.as_tensor(np.stack([e['action_mask'] for e in examples]), device=actions.device, dtype=torch.bool)
        # (B,H) masks whole steps; (B,H,D) also masks per-dimension targets such as absent arms.
        if valid.shape not in (actions.shape[:2], actions.shape) or not valid.any():
            raise ValueError('Expected a nonempty action_mask of shape (B,H) or (B,H,D)')
        return {'action_loss': F.mse_loss(velocity.float()[valid], target.float()[valid])}

    @torch.no_grad()
    def predict_action(self, examples, noise=None, num_inference_steps=None, **kwargs):
        steps = self.num_inference_steps if num_inference_steps is None else int(num_inference_steps)
        if steps < 1:
            raise ValueError('num_inference_steps must be positive')
        device = next(self.parameters()).device
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            prefix = self.prepare_prefix(examples)
            cache = self.prefix_cache(prefix)
            state = self._continuous_state(examples)
            shape = (len(examples), self.action_horizon, self.action_dim)
            absent = None
            if self.delta_flow_noise_std is not None:
                actions, absent = self._delta_flow_source(examples, noise, device)
            else:
                actions = torch.randn(shape, device=device) if noise is None else torch.as_tensor(noise, device=device, dtype=torch.float32).clone()
            if actions.shape != shape or not torch.isfinite(actions).all():
                raise ValueError(f'Expected finite noise with shape {shape}')
            for step in range(steps):
                time = torch.full((len(examples),), 1 - step / steps, device=device, dtype=torch.float32)
                actions = actions - self.velocity(prefix, actions, time, cache=cache, state=state).float() / steps
                if absent is not None:  # Keep absent dimensions zero throughout integration.
                    actions.masked_fill_(absent, 0)
        return {'normalized_actions': actions.float().cpu().numpy()}
