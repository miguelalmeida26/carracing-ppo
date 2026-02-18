import gymnasium as gym
import cv2
import numpy as np


class GrayscaleObservation(gym.ObservationWrapper):
    """
    Convert RGB observations (96x96x3) to grayscale (96x96x1).
    """

    def __init__(self, env):
        super().__init__(env)

        old_space = self.observation_space

        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=(old_space.shape[0], old_space.shape[1], 1),
            dtype=np.uint8,
        )

    def observation(self, obs):
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        gray = np.expand_dims(gray, axis=-1)
        return gray.astype(np.uint8)


def make_preprocessing(env):
    """
    Apply observation preprocessing used for training.
    """
    env = GrayscaleObservation(env)
    return env