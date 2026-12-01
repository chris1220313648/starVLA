"""RoboScope policy for the five-frame, two-camera LIBERO checkpoint."""
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(os.environ["ROBOSCOPE_KIT_ROOT"]) / "examples/groundingpi"))
from policy import GroundingPIPolicy, libero_state
from roboscope_kit import ActionChunk, PolicyCapabilities
from roboscope_kit.server import run

from examples.simBenchmarks.Robotwin.robotwin_eef import image_frame_indices


class LiberoHistoryPolicy(GroundingPIPolicy):
    def load(self, context):
        from deployment.model_server.policy_wrapper import PolicyServerWrapper
        from deployment.model_server.seed_utils import set_seed_everywhere
        from starVLA.model.framework.share_tools import read_mode_config

        name = context.benchmark.name
        checkpoint = Path(context.checkpoint_path).resolve(strict=True)
        self.config, _ = read_mode_config(checkpoint)
        data = self.config["datasets"]["vla_data"]
        model = self.config["framework"]
        action = model["action_model"]
        if (name not in ("libero", "libero_plus") or model["name"] != "GroundingPIPI05"
                or model["vlm_attention_mode"] != "causal" or model["cot_loss_weight"] != 0
                or (action["action_dim"], action["state_dim"], action["action_horizon"]) != (7, 8, 32)
                or (data["history_frames"], data["history_stride"], data["history_padding"]) != (4, 40, "current_at_end")
                or data["image_layout"] != "libero_primary_wrist_side_by_side"
                or data["obs_image_size"] != [224, 448] or not data["normalize_state_on_server"]):
            raise ValueError("Checkpoint does not match the LIBERO history5 causal no-CoT contract")
        self.history_frames = data["history_frames"]
        self.history_stride = data["history_stride"]
        self.history_padding = data["history_padding"]
        self.benchmark = "libero"  # Both simulators use the same gripper convention.
        self.chunk_size = 1
        set_seed_everywhere(7)
        self.wrapper = PolicyServerWrapper(str(checkpoint), unnorm_key="franka")
        return PolicyCapabilities(
            supported_benchmarks=(name,), supported_suites={name: (context.benchmark.suite,)},
            required_features=("images.primary", "images.wrist", "state.proprioception", "language.instruction"),
            supported_action_chunk_sizes=(1,), max_batch_size=1,
            action_representations={name: "libero.delta-eef-v1"}, observation_strides={name: 1},
        )

    def act(self, observation):
        step = observation.step
        if observation.episode_id != self.episode_id or step != self.next_step:
            raise ValueError("Expected consecutive observations from one reset episode per replica")
        features = observation.features
        views = []
        for key in ("images.primary", "images.wrist"):
            frame = features[key]
            if step == 0 and os.environ.get("GROUNDINGPI_VERIFY_PATH") and not np.any(frame):
                raise ValueError(f"Black EGL frame in {key} at step {step}")
            views.append(np.asarray(Image.fromarray(frame).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)))
        self.image_history[step] = np.concatenate(views, axis=1)
        expired = step - (self.history_frames - 1) * self.history_stride - 1
        if expired > 0:
            self.image_history.pop(expired)
        if self.pending_actions is None or not len(self.pending_actions):
            self.history_indices = image_frame_indices(step, self.history_frames, self.history_stride, self.history_padding)
            self.pending_actions = self._predict({
                "image": [self.image_history[index] for index in self.history_indices],
                "lang": features["language.instruction"],
                "state": libero_state(features["state.proprioception"]),
            })
        action = self.pending_actions[:1].copy()
        self.pending_actions = self.pending_actions[1:]
        self.next_step += 1
        return ActionChunk(action)


if __name__ == "__main__":
    run(LiberoHistoryPolicy())
