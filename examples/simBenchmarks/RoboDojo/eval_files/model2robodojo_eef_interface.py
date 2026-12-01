"""StarVLA GroundingPIPI05 EEF20 client adapter for RoboDojo evaluation.

This file is intended to be copied into XPolicyLab as
``XPolicyLab/policy/starVLA_eef/model.py`` (see
``install_into_xpolicylab.sh``).  It keeps the training-time contracts:

* camera order: head, left wrist, right wrist;
* image canvas: 320x384, head on top and the two wrists below;
* image history: five composites with stride 40 RoboDojo frames;
* state/action representation: native EE16 (wxyz) -> EEF20 (rotation-6D);
* action cache: 32 actions, replan every 16 actions.

The StarVLA policy server is expected to run on the H100 machine and is
reached through ``starvla_server_host`` / ``starvla_server_port``.
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any

import numpy as np
from PIL import Image

try:
    from XPolicyLab.model_template import ModelTemplate
except ImportError:  # Also permits direct use from the StarVLA eval_files directory.
    ModelTemplate = object

try:
    from .starvla_ws_client import StarVLAWebSocketClient
except ImportError:
    from starvla_ws_client import StarVLAWebSocketClient


CANVAS_WIDTH = 320
CANVAS_HEIGHT = 384
EXPECTED_IMAGE_COUNT = 5
EXPECTED_ACTION_DIM = 20
EXPECTED_STATE_DIM = 20
EXPECTED_ACTION_CHUNK_SIZE = 32
DEFAULT_EXECUTE_HORIZON = 16
DEFAULT_HISTORY_FRAMES = 4
DEFAULT_HISTORY_STRIDE = 40
DEFAULT_UNNORM_KEY = "robodojo_eef"
_EPS = 1.0e-8

CAMERA_CANDIDATES = (
    ("cam_head", "cam_high", "head_camera"),
    ("cam_left_wrist", "cam_hand_left", "left_camera"),
    ("cam_right_wrist", "cam_hand_right", "right_camera"),
)


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _first_vector(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim == 0:
        array = array.reshape(1)
    elif array.ndim > 1:
        array = array.reshape(-1, array.shape[-1])[0]
    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array.astype(np.float64)).all():
        raise ValueError(f"{name} must be a finite numeric vector")
    return array.astype(np.float64)


def _decode_image(value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim == 3 and array.shape[0] in (1, 3) and array.shape[-1] not in (1, 3):
        array = np.transpose(array, (1, 2, 0))
    if array.ndim != 3 or array.shape[-1] not in (1, 3):
        raise ValueError(f"Expected an HWC RGB image, got shape {array.shape}")
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    if np.issubdtype(array.dtype, np.floating):
        array = np.clip(array, 0.0, 1.0)
        array = (array * 255.0).astype(np.uint8)
    elif array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array, dtype=np.uint8)


def _extract_camera(observation: dict[str, Any], candidates: tuple[str, ...]) -> np.ndarray:
    vision = observation.get("vision", {}) if isinstance(observation, dict) else {}
    for name in candidates:
        if name not in vision:
            continue
        camera = vision[name]
        if isinstance(camera, dict):
            for key in ("color", "rgb", "colors"):
                if key in camera:
                    return _decode_image(camera[key])
        else:
            return _decode_image(camera)
    raise KeyError(f"Missing camera; expected one of {candidates}")


def _compose_canvas(images: list[np.ndarray]) -> np.ndarray:
    if len(images) != 3:
        raise ValueError("Expected head, left-wrist, and right-wrist images")
    canvas = Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT))
    placements = (((320, 256), (0, 0)), ((160, 128), (0, 256)), ((160, 128), (160, 256)))
    for image, (size, position) in zip(images, placements):
        if not isinstance(image, Image.Image):
            image = Image.fromarray(_decode_image(image))
        resized = image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
        canvas.paste(resized, position)
    return np.asarray(canvas, dtype=np.uint8)


def _quaternion_wxyz_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    q = _first_vector(quaternion, "quaternion").astype(np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) <= _EPS:
        raise ValueError("Expected a finite nonzero wxyz quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _matrix_to_quaternion_wxyz(matrix: np.ndarray) -> np.ndarray:
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (3, 3) or not np.isfinite(m).all():
        raise ValueError("Expected a finite 3x3 rotation matrix")
    trace = np.trace(m)
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    quaternion = np.array([w, x, y, z], dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[0] < 0.0:
        quaternion = -quaternion
    return quaternion


def _ee16_to_eef20(ee16: np.ndarray) -> np.ndarray:
    values = np.asarray(ee16, dtype=np.float64)
    if values.shape != (16,) or not np.isfinite(values).all():
        raise ValueError("Expected a finite RoboDojo EE16 state/action")
    arms = []
    for offset in (0, 8):
        pose = values[offset : offset + 7]
        gripper = float(values[offset + 7])
        matrix = _quaternion_wxyz_to_matrix(pose[3:7])
        rotation6 = np.concatenate((matrix[:, 0], matrix[:, 1]))
        arms.append(np.concatenate((pose[:3], rotation6, [gripper])))
    result = np.concatenate(arms).astype(np.float32)
    if result.shape != (20,) or not np.isfinite(result).all():
        raise ValueError("Converted EEF20 state/action is not finite")
    return result


def _eef20_to_ee16(eef20: np.ndarray) -> np.ndarray:
    values = np.asarray(eef20, dtype=np.float64)
    if values.shape != (20,) or not np.isfinite(values).all():
        raise ValueError("Expected a finite EEF20 action")
    arms = []
    for arm in (values[:10], values[10:]):
        a = arm[3:6].copy()
        b = arm[6:9].copy()
        a_norm = np.linalg.norm(a)
        if a_norm <= _EPS:
            a = np.array([1.0, 0.0, 0.0])
            a_norm = 1.0
        a /= a_norm
        b -= np.dot(a, b) * a
        b_norm = np.linalg.norm(b)
        if b_norm <= _EPS:
            basis = np.eye(3)[int(np.argmin(np.abs(a)))]
            b = basis - np.dot(a, basis) * a
            b_norm = np.linalg.norm(b)
        b /= b_norm
        c = np.cross(a, b)
        quaternion = _matrix_to_quaternion_wxyz(np.column_stack((a, b, c)))
        arms.append(np.concatenate((arm[:3], quaternion, [arm[9]])))
    result = np.concatenate(arms).astype(np.float32)
    if result.shape != (16,) or not np.isfinite(result).all():
        raise ValueError("Converted EE16 action is not finite")
    return result


def _history_indices(frame: int, history_frames: int, history_stride: int) -> list[int]:
    if history_frames == 0:
        return [frame]
    if history_frames != 4 or history_stride <= 0:
        raise ValueError("This checkpoint requires history_frames=4 and a positive history_stride")
    window = [frame - offset for offset in range((history_frames - 1) * history_stride, -1, -history_stride)]
    indices = [0] + [index for index in window if index >= 0]
    return indices + [frame] * (history_frames + 1 - len(indices))


class Model(ModelTemplate):
    """XPolicyLab adapter for the RoboDojo EEF20 GroundingPIPI05 checkpoint."""

    def __init__(self, model_cfg: dict[str, Any]):
        self.model_cfg = dict(model_cfg)

        host = str(self.model_cfg.get("starvla_server_host", "127.0.0.1"))
        port = int(self.model_cfg.get("starvla_server_port", 29655))
        self.client = StarVLAWebSocketClient(host, port)
        self.server_metadata = self.client.get_server_metadata()

        self.unnorm_key = self.model_cfg.get("unnorm_key", DEFAULT_UNNORM_KEY)
        if self.unnorm_key in (None, "", "null", "None", "auto"):
            self.unnorm_key = None
        self.execute_horizon = int(self.model_cfg.get("execute_horizon", DEFAULT_EXECUTE_HORIZON))
        self.history_frames = int(self.model_cfg.get("history_frames", DEFAULT_HISTORY_FRAMES))
        self.history_stride = int(self.model_cfg.get("history_stride", DEFAULT_HISTORY_STRIDE))
        self.use_ddim = _as_bool(self.model_cfg.get("use_ddim", True), True)
        self.num_ddim_steps = int(self.model_cfg.get("num_ddim_steps", 10))
        self.action_chunk_size = int(self.server_metadata["action_chunk_size"])
        self.quaternion_order = str(self.server_metadata.get("quaternion_order", "wxyz"))

        self._validate_server_contract()

        history_capacity = self.history_frames * self.history_stride + 1
        self._history_by_env: dict[int, deque[np.ndarray]] = {}
        self._initial_image_by_env: dict[int, np.ndarray] = {}
        self._frame_by_env: dict[int, int] = {}
        self._step_by_env: dict[int, int] = {}
        self._action_chunks_by_env: dict[int, np.ndarray] = {}
        self._obs_by_env: dict[int, dict[str, Any]] = {}
        self._latest_env_idx_list = [0]

        print(
            "[starVLA_eef] connected "
            f"host={host}:{port}, chunk={self.action_chunk_size}, "
            f"execute={self.execute_horizon}, history={self.history_frames}x"
            f"{self.history_stride}, unnorm_key={self.unnorm_key}, "
            f"metadata={self.server_metadata}"
        )

    def _validate_server_contract(self) -> None:
        if self.quaternion_order != "wxyz":
            raise ValueError(f"This RoboDojo EEF adapter expects wxyz, server reported {self.quaternion_order!r}")
        if self.action_chunk_size != EXPECTED_ACTION_CHUNK_SIZE:
            raise ValueError(f"Expected action_chunk_size={EXPECTED_ACTION_CHUNK_SIZE}, got {self.action_chunk_size}")
        if self.execute_horizon <= 0 or self.execute_horizon > self.action_chunk_size:
            raise ValueError("execute_horizon must be in [1, action_chunk_size]")
        if self.num_ddim_steps <= 0:
            raise ValueError("num_ddim_steps must be positive")

        image_size = self.server_metadata.get("training_obs_image_size")
        if list(image_size or []) != [CANVAS_HEIGHT, CANVAS_WIDTH]:
            raise ValueError(f"Expected training_obs_image_size=[384,320], got {image_size!r}")

        available_keys = self.server_metadata.get("available_unnorm_keys", [])
        if self.unnorm_key is not None and self.unnorm_key not in available_keys:
            raise ValueError(f"Server lacks unnorm_key={self.unnorm_key!r}; available={available_keys!r}")

    def _extract_instruction(self, observation: dict[str, Any]) -> str:
        instruction = observation.get("instruction", observation.get("instructions"))
        if isinstance(instruction, (list, tuple)):
            instruction = instruction[0] if instruction else None
        instruction = str(instruction).strip() if instruction not in (None, "") else ""
        return instruction or str(self.model_cfg.get("task_name", "")).strip()

    def _extract_ee16(self, observation: dict[str, Any]) -> np.ndarray:
        state = observation.get("state", {})
        if not isinstance(state, dict):
            raise ValueError("RoboDojo observation['state'] must be a mapping")
        left_pose = _first_vector(state["left_ee_pose"], "state.left_ee_pose")
        left_gripper = _first_vector(state["left_ee_joint_state"], "state.left_ee_joint_state")
        right_pose = _first_vector(state["right_ee_pose"], "state.right_ee_pose")
        right_gripper = _first_vector(state["right_ee_joint_state"], "state.right_ee_joint_state")
        if left_pose.shape != (7,) or right_pose.shape != (7,):
            raise ValueError("Expected 7-D wxyz left/right EE poses")
        if left_gripper.size != 1 or right_gripper.size != 1:
            raise ValueError("Expected one-dimensional left/right gripper state")
        return np.concatenate((left_pose, left_gripper[:1], right_pose, right_gripper[:1])).astype(np.float32)

    def _history_image(self, env_idx: int, index: int) -> np.ndarray:
        if index == 0:
            return self._initial_image_by_env[env_idx]
        history = self._history_by_env[env_idx]
        start = max(0, self._frame_by_env[env_idx] - (len(history) - 1))
        if index < start or index - start >= len(history):
            raise IndexError(f"History frame {index} is unavailable; current start={start}, length={len(history)}")
        return history[index - start]

    def _history_images(self, env_idx: int) -> list[np.ndarray]:
        frame = self._frame_by_env[env_idx] - 1
        if frame < 0:
            raise AssertionError("update_obs must be called before inference")
        return [self._history_image(env_idx, index) for index in _history_indices(frame, self.history_frames, self.history_stride)]

    def _convert_obs(self, observation: dict[str, Any], env_idx: int) -> dict[str, Any]:
        images = [_extract_camera(observation, candidates) for candidates in CAMERA_CANDIDATES]
        current_canvas = _compose_canvas(images)
        frame = self._frame_by_env.get(env_idx, 0)
        if frame == 0:
            self._initial_image_by_env[env_idx] = current_canvas
        history = self._history_by_env.setdefault(
            env_idx, deque(maxlen=self.history_frames * self.history_stride + 1)
        )
        history.append(current_canvas)
        self._frame_by_env[env_idx] = frame + 1

        state20 = _ee16_to_eef20(self._extract_ee16(observation))
        return {
            "lang": self._extract_instruction(observation),
            "image": self._history_images(env_idx),
            "state": state20,
        }

    def update_obs(self, obs: dict[str, Any]) -> None:
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        self._latest_env_idx_list = []
        for obs in obs_list:
            env_idx = int(obs.get("env_idx", 0))
            self._latest_env_idx_list.append(env_idx)
            self._obs_by_env[env_idx] = self._convert_obs(obs, env_idx)

    def _infer_chunk(self, env_idx: int) -> np.ndarray:
        example = self._obs_by_env[env_idx]
        request = {
            "examples": [example],
            "do_sample": False,
            "use_ddim": self.use_ddim,
            "num_ddim_steps": self.num_ddim_steps,
        }
        if self.unnorm_key is not None:
            request["unnorm_key"] = self.unnorm_key
        response = self.client.predict_action(request)
        actions = np.asarray(response["data"]["actions"][0], dtype=np.float32)
        if actions.shape != (self.action_chunk_size, EXPECTED_ACTION_DIM):
            raise ValueError(f"Expected action chunk ({self.action_chunk_size},20), got {actions.shape}")
        if not np.isfinite(actions).all():
            raise ValueError("StarVLA returned non-finite EEF20 actions")
        return actions

    def _next_action_vector(self, env_idx: int) -> np.ndarray:
        step = self._step_by_env.get(env_idx, 0)
        chunk = self._action_chunks_by_env.get(env_idx)
        if chunk is None or step % self.execute_horizon == 0:
            chunk = self._infer_chunk(env_idx)
            self._action_chunks_by_env[env_idx] = chunk
        action_idx = min(step % self.execute_horizon, len(chunk) - 1)
        self._step_by_env[env_idx] = step + 1
        return np.asarray(chunk[action_idx], dtype=np.float32)

    def _action_dict(self, eef20: np.ndarray) -> dict[str, np.ndarray]:
        ee16 = _eef20_to_ee16(eef20)
        return {
            "left_ee_pose": ee16[0:7].astype(np.float32),
            "left_ee_joint_state": ee16[7:8].astype(np.float32),
            "right_ee_pose": ee16[8:15].astype(np.float32),
            "right_ee_joint_state": ee16[15:16].astype(np.float32),
        }

    def get_action(self) -> list[dict[str, np.ndarray]]:
        return self.get_action_batch(env_idx_list=[self._latest_env_idx_list[0]])[0]

    def get_action_batch(self, env_idx_list=None) -> list[list[dict[str, np.ndarray]]]:
        env_idx_list = env_idx_list if env_idx_list is not None else self._latest_env_idx_list
        return [[self._action_dict(self._next_action_vector(int(env_idx)))] for env_idx in env_idx_list]

    def reset(self) -> None:
        self._history_by_env.clear()
        self._initial_image_by_env.clear()
        self._frame_by_env.clear()
        self._step_by_env.clear()
        self._action_chunks_by_env.clear()
        self._obs_by_env.clear()
        self._latest_env_idx_list = [0]

    def prepare_case(self, case_meta=None) -> None:
        self.reset()

    def close(self) -> None:
        self.client.close()