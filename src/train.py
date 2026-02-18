import argparse
import json
from datetime import datetime
from pathlib import Path

import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.utils import get_linear_fn

from src.envs import make_env


N_ENVS = 8  # fixed (your choice)


def parse_args():
    p = argparse.ArgumentParser(description="Train PPO on CarRacing-v3 (Stable-Baselines3).")
    p.add_argument("--config", type=str, default="configs/4.json", help="Path to a JSON config file.")
    p.add_argument("--total-timesteps", type=int, default=12_000_000)
    p.add_argument("--runs-dir", type=str, default="runs")
    p.add_argument("--run-name", type=str, default=None, help="Optional name for the run folder.")
    p.add_argument("--seed", type=int, default=None, help="Training seed (default: None).")
    p.add_argument("--eval-seed", type=int, default=123)
    return p.parse_args()


def load_hyperparams(config_path: str) -> dict:
    cfg = json.loads(Path(config_path).read_text())

    lr = cfg.get("learning_rate")
    if isinstance(lr, dict):
        if lr.get("type") != "linear":
            raise ValueError("Only learning_rate type supported is: linear")
        start = float(lr["start"])
        end = float(lr["end"])
        end_fraction = float(lr.get("end_fraction", 1.0))
        cfg["learning_rate"] = get_linear_fn(start, end, end_fraction)

    return cfg


def main():
    args = parse_args()

    device = "cuda" if th.cuda.is_available() else "cpu"
    hyperparams = load_hyperparams(args.config)

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    cfg_stem = Path(args.config).stem
    run_name = args.run_name or f"cfg{cfg_stem}_{ts}"
    run_dir = Path(args.runs_dir) / run_name

    log_dir = run_dir / "logs"              # tensorboard + EvalCallback logs (evaluations.npz)
    ckpt_dir = run_dir / "checkpoints"      # periodic checkpoints + latest.zip
    best_dir = run_dir / "best_model"       # best_model.zip

    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_dir.mkdir(parents=True, exist_ok=True)

    # Save an exact snapshot of how this run was launched
    config_used = {
        "config_path": args.config,
        "total_timesteps": args.total_timesteps,
        "n_envs": N_ENVS,
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "device": device,
        "hyperparams": {k: (str(v) if callable(v) else v) for k, v in hyperparams.items()},
    }
    (run_dir / "config_used.json").write_text(json.dumps(config_used, indent=2))

    train_env = make_env(mode="train", n_envs=N_ENVS, seed=args.seed)
    eval_env = make_env(mode="eval", seed=args.eval_seed)

    checkpoint_callback = CheckpointCallback(
        save_freq=max(1, 100_000 // N_ENVS),
        save_path=str(ckpt_dir),
        name_prefix="ppo_carracing",
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(best_dir),  # best_model.zip
        log_path=str(log_dir),               # evaluations.npz
        eval_freq=max(1, 25_000 // N_ENVS),
        deterministic=True,
        render=False,
    )

    model = PPO(
        "CnnPolicy",
        train_env,
        verbose=1,
        tensorboard_log=str(log_dir),  # events.out.tfevents...
        device=device,
        **hyperparams,
    )

    model.learn(
        total_timesteps=args.total_timesteps,
        callback=[checkpoint_callback, eval_callback],
        tb_log_name="PPO_CarRacing",
    )

    latest_path = ckpt_dir / "latest.zip"
    model.save(str(latest_path))
    print(f"Saved latest model to: {latest_path}")


if __name__ == "__main__":
    main()