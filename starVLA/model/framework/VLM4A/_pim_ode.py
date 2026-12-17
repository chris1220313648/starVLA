"""Physical-time Euler policies in PIM's normalized, chunk-relative EEF20 coordinates."""
from functools import partial

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .PI0 import _norm
from .GroundingPIPI05 import GroundingPIPI05
from ._pim_flash_mask import JointFlashMasks


class FiLMField(nn.Module):
    def __init__(self, condition_dim, action_dim, state_dim):
        super().__init__()
        width = 512
        self.query = nn.Parameter(torch.randn(1, 1, condition_dim) * 0.02)
        self.input = nn.Linear(action_dim + state_dim, width)
        self.layers = nn.ModuleList(nn.Linear(width, width) for _ in range(4))
        self.film = nn.ModuleList(nn.Linear(condition_dim, 2 * width) for _ in self.layers)
        self.output = nn.Linear(width, action_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, action, state, modulation):
        if action.ndim == 3:
            state = state[:, None].expand(-1, action.shape[1], -1)
            modulation = [(scale[:, None], shift[:, None]) for scale, shift in modulation]
        hidden = self.input(torch.cat((action, state), dim=-1))
        for layer, (scale, shift) in zip(self.layers, modulation, strict=True):
            hidden = hidden + F.silu(layer(hidden) * (1 + scale) + shift)
        return self.output(hidden).float()


class PimODEPolicy(GroundingPIPI05):
    def _init_action_model(self, cfg):
        self.field = str(cfg.ode_field)
        self.teacher_forcing = bool(cfg.get('teacher_forcing', False))
        self.dt = 1 / float(self.config.datasets.vla_data.fps)
        if (self.action_dim, self.state_dim, self.action_horizon) != (20, 20, 32) or self.dt != 1 / 50:
            raise ValueError('RoboTwin PIM ODE requires EEF20, horizon 32 and 50 Hz')
        if self.field == 'expert':
            return super()._init_action_model(cfg)
        if self.field != 'mlp':
            raise ValueError(f'Unknown PIM ODE field {self.field}')
        self.action_model = FiLMField(self.language_model.config.hidden_size, self.action_dim, self.state_dim)
        return {'backbone': self.language_model.layers[0].self_attn.k_proj.weight,
                'query': self.action_model.query, 'decoder': self.action_model.output.weight}

    def _run(self, fn, *args):
        if self.training and self.gradient_checkpointing and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def _expert_velocity(self, current, state, cache, mask, prefix_valid, positions, time):
        head = self.action_model
        single = current.ndim == 2
        actions = current[:, None] if single else current
        suffix, _, _, cond = head.embed_action_suffix(state, actions, time)
        count = actions.shape[1]
        if count > 1:
            # Each transition keeps its own two-token suffix through every layer.
            # Its state token can see its action (as in rollout), but no other demonstration.
            states = suffix[:, :1].expand(-1, count, -1)
            suffix = torch.stack((states, suffix[:, 1:]), dim=2).flatten(1, 2)
            positions = positions.repeat(1, count)
            group = torch.arange(count, device=actions.device).repeat_interleave(2)
            within_pair = group[:, None] == group[None, :]
            prefix_keys = prefix_valid[:, None, :].expand(-1, 2 * count, -1)
            mask = torch.cat((prefix_keys, within_pair.expand(len(actions), -1, -1)), dim=-1)[:, None]

        for index, (key, value) in enumerate(cache):
            suffix = self._action_layer(index, suffix, cond, positions, key, value, mask)
        suffix, _ = _norm(head.norm, suffix[:, 1::2], cond)
        velocity = head.action_out_proj(suffix.to(head.action_out_proj.weight.dtype)).float()
        return velocity[:, 0] if single else velocity

    def _conditioned_field(self, examples):
        prefix, valid = self.prepare_prefix(examples)
        state = self._continuous_state(examples)
        current = torch.as_tensor(np.stack([e['ode_start'] for e in examples]),
                                  device=prefix.device, dtype=torch.float32)
        if current.shape != state.shape or not torch.isfinite(current).all():
            raise ValueError('Expected a finite normalized EEF20 ODE starting point per example')
        if self.field == 'mlp':
            query = self.action_model.query.to(prefix).expand(prefix.shape[0], -1, -1)
            prefix = torch.cat((prefix, query), dim=1)
            valid = torch.cat((valid, valid.new_ones((len(examples), 1))), dim=1)
        positions = (valid.long().cumsum(-1) - 1).clamp_min(0)
        mask = JointFlashMasks.from_batch(valid, 2) if self.attn_implementation == 'flash_attention_2' else valid
        if self.field == 'mlp':
            attn = mask.prefix if isinstance(mask, JointFlashMasks) else mask
            for i in range(len(self.language_model.layers)):
                prefix, _, _ = self._run(partial(self._ki_layer, i), prefix, attn, positions)
            condition = self.language_model.norm(prefix[:, -1])
            modulation = [layer(condition).chunk(2, dim=-1) for layer in self.action_model.film]
            velocity = partial(self.action_model, state=state, modulation=modulation)
        else:
            cache = []
            for i in range(len(self.language_model.layers)):
                prefix, key, value = self._run(partial(self._prefix_layer, i), prefix, mask, positions)
                cache.append((key, value))
            suffix_pos = valid.sum(-1)[:, None] + torch.arange(2, device=valid.device)
            field = partial(self._expert_velocity, state=state, cache=cache, mask=mask,
                            prefix_valid=valid, positions=suffix_pos, time=state.new_zeros(len(examples)))
            velocity = partial(self._run, field)
        return velocity, current

    def _path(self, examples):
        velocity, current = self._conditioned_field(examples)
        path = []
        for _ in range(self.action_horizon):
            current = current + self.dt * velocity(current)
            path.append(current)
        return torch.stack(path, dim=1)

    def forward(self, examples, **kwargs):
        device = next(self.parameters()).device
        targets = torch.as_tensor(np.stack([e['action'] for e in examples]), device=device, dtype=torch.float32)
        mask = torch.as_tensor(np.stack([e['action_mask'] for e in examples]), device=device, dtype=torch.bool)
        shape = (len(examples), self.action_horizon, self.action_dim)
        if targets.shape != shape or mask.shape not in (shape, shape[:2]) or not mask.any():
            raise ValueError('Invalid EEF20 path targets or action mask')
        if not self.teacher_forcing:
            return {'action_loss': F.mse_loss(self._path(examples)[mask], targets[mask])}

        velocity, start = self._conditioned_field(examples)
        valid_dims = mask[:, :, None] if mask.ndim == 2 else mask
        demo = targets.masked_fill(~valid_dims, 0)
        previous = torch.cat((start[:, None], demo[:, :-1]), dim=1)
        previous_valid = torch.cat((torch.ones_like(mask[:, :1]), mask[:, :-1]), dim=1)
        valid = mask & previous_valid
        if not valid.any():
            raise ValueError('No valid demonstration transitions')
        delta = self.dt * velocity(previous)
        return {'action_loss': F.mse_loss(delta[valid], (demo - previous)[valid])}

    @torch.no_grad()
    def predict_action(self, examples, **kwargs):
        device = next(self.parameters()).device
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            path = self._path(examples)
        return {'normalized_actions': path.cpu().numpy()}
