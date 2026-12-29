"""RoboScope policy for multi-view PIM with chunk-relative EEF20 actions."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(os.environ['STARVLA_ROOT'])
KIT = Path(os.environ.get('ROBOSCOPE_KIT_ROOT', ROOT.parent / 'RoboScope-Kit'))
sys.path.insert(0, str(KIT / 'examples/groundingpi'))
from policy import GroundingPIPolicy, convert_actions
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

    def _predict(self, example):
        """Check the wrapper against direct inference using the same noise and raw chunk anchor."""
        import torch

        marker = os.environ.get('GROUNDINGPI_VERIFY_PATH') if not self.verified else None
        with torch.inference_mode():
            if marker:
                processor = self.wrapper.get_norm_processor()
                anchor = example['state']
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    inputs = dict(example, state=processor.apply_state(anchor))
                    predicted = self.wrapper._framework.predict_action(examples=[inputs], do_sample=False)
                    reference = processor.unapply_actions(predicted['normalized_actions'][0], anchor=anchor)
            actions = self.wrapper.predict_action(examples=[example], do_sample=False)['actions'][0]
            if marker:
                np.testing.assert_allclose(actions, reference, rtol=1e-5, atol=1e-5)
                Path(marker.format(pid=os.getpid())).write_text(json.dumps({
                    'native_inference_parity': True,
                    'max_absolute_error': float(np.max(np.abs(actions - reference))),
                    'action_shape': list(actions.shape), 'state_shape': list(anchor.shape),
                    'returned_action_chunk_size': self.chunk_size,
                }))
                self.verified = True
        return convert_actions(actions, self.benchmark, self.config)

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
