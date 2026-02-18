import gymnasium as gym
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    VecMonitor,
    VecFrameStack,
    VecTransposeImage,
)

from src.env_wrappers import make_preprocessing


def make_single_env(seed=None, render_mode=None):
    """
    Create a single CarRacing-v3 environment with preprocessing applied.
    """

    def _init():
        env = gym.make(
            "CarRacing-v3",
            continuous=True,
            render_mode=render_mode,
        )

        env = make_preprocessing(env)

        if seed is not None:
            env.reset(seed=seed)

        return env

    return _init


def make_env(mode="train", n_envs=8, seed=None, n_stack=4):
    """
    Create vectorized environments used for training, evaluation or rendering.

    Pipeline:
    DummyVecEnv → VecMonitor → VecTransposeImage → VecFrameStack
    """

    mode = mode.lower()

    if mode == "train":
        render_mode = None
        if seed is None:
            env_fns = [
                make_single_env(seed=None, render_mode=render_mode)
                for _ in range(n_envs)
            ]
        else:
            env_fns = [
                make_single_env(seed=seed, render_mode=render_mode)
                for _ in range(n_envs)
            ]

    elif mode == "eval":
        render_mode = None
        if seed is None:
            seed = 123
        env_fns = [make_single_env(seed=seed, render_mode=render_mode)]

    elif mode == "human":
        render_mode = "human"
        if seed is None:
            seed = 123
        env_fns = [make_single_env(seed=seed, render_mode=render_mode)]

    elif mode == "hud":
        render_mode = "rgb_array"
        if seed is None:
            seed = 123
        env_fns = [make_single_env(seed=seed, render_mode=render_mode)]

    else:
        raise ValueError("Unknown mode. Use: train, eval, human, hud")

    env = DummyVecEnv(env_fns)
    env = VecMonitor(env)

    # Convert observations to CHW for CnnPolicy
    env = VecTransposeImage(env)

    # Frame stacking adds temporal information
    env = VecFrameStack(env, n_stack=n_stack, channels_order="first")

    return env