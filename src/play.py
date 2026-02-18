import argparse
import time

import torch as th
from stable_baselines3 import PPO

from src.envs import make_env


def parse_args():
    p = argparse.ArgumentParser(description="Visual test: run a trained agent in CarRacing-v3.")
    p.add_argument("--model", type=str, default="best_model.zip", help="Path to SB3 model .zip")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--sleep", type=float, default=0.01, help="Sleep between steps (seconds).")
    p.add_argument("--device", type=str, default=None, help="cpu, cuda, or leave empty for auto")
    return p.parse_args()


def main():
    args = parse_args()

    device = args.device or ("cuda" if th.cuda.is_available() else "cpu")
    print(f"Loading model: {args.model} | Device: {device}")

    env = make_env(mode="human", seed=args.seed)
    model = PPO.load(args.model, env=env, device=device)

    obs = env.reset()
    total_reward = 0.0

    for _step in range(args.max_steps):
        action, _ = model.predict(obs, deterministic=True)

        # VecEnv API (SB3): 4 returns
        obs, reward, done, _info = env.step(action)

        total_reward += float(reward[0])

        if bool(done[0]):
            break

        if args.sleep:
            time.sleep(args.sleep)

    print(f"Episode finished | Total reward: {total_reward:.2f}")
    env.close()
    print("Visual test completed.")


if __name__ == "__main__":
    main()
