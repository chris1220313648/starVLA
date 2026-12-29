"""Serve EEF actions using the current state and this episode's executed commands."""

import numpy as np

from starVLA.dataloader.v00_eef_lerobot import (
    ARMS, EPS, ROTVEC_DIM, action_representation, eef_dim, encode_past_actions,
    matrix_to_rot6d, normalize, rot6d_to_matrix, state_rel_rotvec_to_abs,
)


class DeltaFlowActionProcessor:
    """Normalize absolute EEF input and return absolute commands in arm-base coordinates."""

    action_keys = ["action.eef"]
    state_keys = ["state.eef"]

    def __init__(self, data_cfg, stats, unnorm_key, horizon):
        rotation = data_cfg.get("rotation_representation", "rot6d")
        if rotation not in ("rotvector", "rot6d"):
            raise ValueError(f"Unsupported EEF rotation: {rotation}")
        self.dim = eef_dim(data_cfg)
        self.representation = action_representation(data_cfg)
        self.eef_format = f"absolute left/right [xyz, {rotation}, gripper] with explicit arms"
        self.multi_view = data_cfg.get("image_input_mode") == "multi_view"
        self.available_unnorm_keys = list(stats)
        self.unnorm_key = unnorm_key or data_cfg.get("stats_key") or (next(iter(stats)) if len(stats) == 1 else None)
        if self.unnorm_key not in stats:
            raise ValueError(f"Expected a normalization key in {list(stats)}")
        self.stats = stats[self.unnorm_key]
        self.horizon = horizon
        for key in ("state", "action"):
            for name in ("norm_low", "norm_high", "norm_clip"):
                values = np.asarray(self.stats[key][name])
                if values.shape != (self.dim,) or not np.isfinite(values).all():
                    raise ValueError(f"Expected finite EEF statistics for {key}.{name}")

    def _prepare(self, example):
        if self.multi_view and (not example.get("image_labels") or len(example["image_labels"]) != len(example["image"])):
            raise ValueError("Supply the training image_labels in the same order as the camera views")
        if "executed_actions" not in example:
            raise ValueError("Supply executed_actions from this episode. Send [] at reset.")
        arms = example.get("arms")
        if not isinstance(arms, (list, tuple)):
            raise ValueError("Supply arms as a list of active arms ('left', 'right')")
        state = np.asarray(example.get("state"), dtype=np.float64)
        if state.shape == (1, self.dim):
            state = state[0]
        history_action = encode_past_actions(
            example["executed_actions"], state, arms, self.stats["action"], self.horizon, self.representation
        )
        state_token = np.where(history_action["action_present"], normalize(state[None], self.stats["state"]), 0.0)
        return dict(example, state=state_token, **history_action)

    def _absolute(self, actions, states):
        relative = self.representation == "state_rel_so3"
        if self.dim == ROTVEC_DIM:
            return state_rel_rotvec_to_abs(actions, states) if relative else actions
        # Each rot6d arm stores xyz, the first two rotation columns, then the gripper.
        poses = actions.reshape(*actions.shape[:2], len(ARMS), -1)
        rotation = rot6d_to_matrix(poses[..., 3:9])
        if relative:
            anchors = states.reshape(*states.shape[:2], len(ARMS), -1)
            poses[..., :3] += anchors[..., :3]
            rotation = rotation @ rot6d_to_matrix(anchors[..., 3:9])
        poses[..., 3:9] = matrix_to_rot6d(rotation)
        return actions

    def predict_action(self, framework, examples, **kwargs):
        prepared = [self._prepare(example) for example in examples]
        # msgpack arrays may be read-only.
        noise = kwargs.get("noise")
        if isinstance(noise, np.ndarray) and not noise.flags.writeable:
            kwargs["noise"] = noise.copy()
        out = framework.predict_action(examples=prepared, **kwargs)
        normalized = np.asarray(out["normalized_actions"], dtype=np.float32)
        if normalized.shape != (len(examples), self.horizon, self.dim) or not np.isfinite(normalized).all():
            raise ValueError("Expected finite normalized actions of shape (batch, horizon, action_dim)")
        stats = self.stats["action"]
        low, high, bound = (np.asarray(stats[k], dtype=np.float32) for k in ("norm_low", "norm_high", "norm_clip"))
        actions = low + (np.clip(normalized, -bound, bound) + 1) * 0.5 * np.maximum(high - low, EPS)
        states = np.stack([np.asarray(e["state"]).reshape(1, self.dim) for e in examples])
        absolute = self._absolute(actions, states)
        # Quantile clipping permits extrapolation beyond each gripper's physical range.
        if "min" in stats and "max" in stats:
            width = self.dim // len(ARMS)
            grip = slice(width - 1, None, width)
            absolute[..., grip] = np.clip(absolute[..., grip], stats["min"][grip], stats["max"][grip])
        present = np.stack([e["action_present"] for e in prepared])
        return {"actions": np.where(present[:, None], absolute, 0).astype(np.float32)}
