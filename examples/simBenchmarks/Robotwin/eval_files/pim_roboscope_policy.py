"""RoboScope policy for the RoboTwin PIM 0.0 multi-view / state_rel_so3 recipe."""
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(os.environ['STARVLA_ROOT'])
sys.path.insert(0, str(ROOT.parent / 'RoboScope-Kit/examples/groundingpi'))
from policy import GroundingPIPolicy
from roboscope_kit import ActionChunk
from roboscope_kit.server import run
from examples.simBenchmarks.Robotwin.robotwin_eef import OdeExecutionHistory, eef20, pim_ode_start
from starVLA.dataloader import v00_eef_lerobot as pim


class PimRobotwinPolicy(GroundingPIPolicy):
    def reset(self, context):
        super().reset(context)
        self.ode_history = OdeExecutionHistory()

    def load(self, context):
        capabilities = super().load(context)
        data = self.config['datasets']['vla_data']
        if (self.benchmark != 'robotwin' or self.history_frames or self.chunk_size != 32
                or data.get('image_input_mode') != 'multi_view' or data.get('quaternion_order') != 'wxyz'
                or data.get('action_representation') != 'state_rel_so3' or not self.wrapper.get_norm_processor().chunk_relative):
            raise ValueError('Expected the 32-step, wxyz, multi-view RoboTwin PIM checkpoint')
        return capabilities

    def act(self, observation):
        features = observation.features
        images, labels = [], []
        for i, (view, key) in enumerate(zip(pim.VIEWS, ('images.head', 'images.left_wrist', 'images.right_wrist')), 1):
            rgb = np.asarray(features[key])
            if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
                raise ValueError(f'Expected RGB uint8 image for {key}')
            if not self.verified and np.ptp(rgb) == 0:
                raise ValueError(f'Blank first frame for {key}')
            images.append(pim.resize_to_grid(Image.fromarray(rgb)))
            labels.append(pim.DEFAULT_IMAGE_LABEL_FORMAT.format(index=i, view=pim.VIEW_LABELS[view]))
        raw = np.asarray(features['state.endpose'])
        if raw.shape != (16,):
            raise ValueError('Expected left/right endpose and gripper (16,)')
        state = eef20(raw[:7], raw[8:15], raw[7], raw[15], quaternion_order='wxyz')[None]
        example = dict(image=images, image_labels=labels, state=state, lang=features['language.instruction'])
        if self.config['framework']['action_model'].get('ode_field'):
            reference = self.ode_history.reference(observation.episode_id, observation.step, state)
            example['ode_start'] = pim_ode_start(reference, state, self.wrapper.get_norm_processor().stats['action'])
            commands = self._predict(example)
            self.ode_history.remember(observation.episode_id, observation.step, commands)
            return ActionChunk(commands)
        return ActionChunk(self._predict(example))


if __name__ == '__main__':
    run(PimRobotwinPolicy())
