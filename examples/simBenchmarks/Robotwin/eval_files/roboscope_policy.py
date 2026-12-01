"""GroundingPI policy with independent history for workers sharing a replica."""
from copy import copy
from pathlib import Path
import sys

KIT = Path(__file__).resolve().parents[5] / 'RoboScope-Kit'
sys.path.insert(0, str(KIT / 'examples/groundingpi'))

from policy import GroundingPIPolicy
from roboscope_kit.server import run


class ConcurrentGroundingPIPolicy(GroundingPIPolicy):
    def __init__(self):
        self.episodes = {}
        super().__init__()

    def reset(self, context):
        if context is None:
            self.episodes.clear()
            super().reset(None)
            return
        # Share loaded model weights; reset allocates this episode's own buffers.
        episode = copy(self)
        GroundingPIPolicy.reset(episode, context)
        self.episodes[context.episode_id] = episode

    def act(self, observation):
        if not self.history_frames:
            return super().act(observation)
        if observation.episode_id not in self.episodes:
            raise ValueError('History observations require an episode reset')
        episode = self.episodes[observation.episode_id]
        episode.verified = self.verified
        action = GroundingPIPolicy.act(episode, observation)
        self.verified = episode.verified
        return action

    def end_episode(self, episode_id):
        self.episodes.pop(episode_id, None)


if __name__ == '__main__':
    run(ConcurrentGroundingPIPolicy())
