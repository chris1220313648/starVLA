"""LIBERO two-camera history using the same frame selection as RoboTwin."""
import random

import numpy as np
from PIL import Image, ImageEnhance

from examples.simBenchmarks.Robotwin.robotwin_eef import image_frame_indices
from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset


class LiberoHistoryDataset(LeRobotSingleDataset):
    def __init__(self, *args, **kwargs):
        cfg = kwargs['data_cfg']
        self.history_frames = int(cfg.get('history_frames', 4))
        self.history_stride = int(cfg.get('history_stride', 40))
        self.history_padding = cfg.get('history_padding', 'current_at_end')
        image_frame_indices(0, self.history_frames, self.history_stride, self.history_padding)
        self.color_jitter = float(cfg.get('color_jitter', 0.0))
        if self.history_frames != 4 or not 0 <= self.color_jitter <= 1:
            raise ValueError('LIBERO history requires four window frames and color_jitter in [0, 1]')
        if list(cfg.image_size) != [224, 448] or list(cfg.obs_image_size) != [224, 448]:
            raise ValueError('LIBERO history requires two 224x224 views on a 448x224 canvas')
        super().__init__(*args, **kwargs)

    def get_video(self, trajectory_id, key, base_index):
        indices = image_frame_indices(base_index, self.history_frames, self.history_stride, self.history_padding)
        # The base reader handles v3 video shard offsets and episode boundaries.
        self.delta_indices[key] = np.asarray(indices) - base_index
        return super().get_video(trajectory_id, key, base_index)

    def get_step_data(self, trajectory_id, base_index):
        data = super().get_step_data(trajectory_id, base_index)
        action_key = self.modality_keys['action'][0]
        steps = base_index + self.delta_indices[action_key]
        length = self.trajectory_lengths[self.get_trajectory_index(trajectory_id)]
        data['action_mask'] = (steps >= 0) & (steps < length)
        return data

    def _pack_sample(self, data):
        sample = super()._pack_sample(data)
        sample['action_mask'] = data['action_mask']
        cameras = [data[key] for key in self.modality_keys['video']]
        if len(cameras) != 2 or any(len(frames) != 5 for frames in cameras):
            raise ValueError('Expected five frames from each LIBERO camera')
        images = []
        for primary, wrist in zip(*cameras):
            canvas = Image.new('RGB', (448, 224))
            for x, frame in ((0, primary), (224, wrist)):
                canvas.paste(Image.fromarray(frame).convert('RGB').resize((224, 224), Image.Resampling.BILINEAR), (x, 0))
            images.append(canvas)
        # Share augmentation factors across cameras and time, as in RoboTwin.
        for enhance in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
            if self.color_jitter:
                factor = random.uniform(1 - self.color_jitter, 1 + self.color_jitter)
                images = [enhance(image).enhance(factor) for image in images]
        sample['image'] = images
        return sample
