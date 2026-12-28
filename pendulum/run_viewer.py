from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import mujoco.viewer

from src.algos import load_checkpoint
from src.env import DoubleCartPoleEnv

DEFAULT_CHECKPOINT = "runs/cem_test/cem_dense_lag0_seed0/best_model"


def _resolve_checkpoint(path_str: str) -> str:
    p = Path(path_str)
    if (p / "checkpoint.json").exists():
        return str(p)
    best = p / "cem_dense_lag0_seed0" / "best_model"
    if (best / "checkpoint.json").exists():
        return str(best)
    return path_str


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize any trained Double Cart-Pole checkpoint in MuJoCo.")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT, help="Checkpoint dir or .npy file.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--action-lag-steps", type=int, default=None)
    parser.add_argument("--obs-lag-steps", type=int, default=None)
    parser.add_argument("--obs-noise-std", type=float, default=None)
    parser.add_argument("--realtime-scale", type=float, default=1.0, help="Playback speed multiplier.")
    parser.add_argument(
        "--headless-steps",
        type=int,
        default=0,
        help="If > 0, run N steps without opening GUI viewer (useful for verification).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    ckpt_path = _resolve_checkpoint(args.checkpoint)
    bundle = load_checkpoint(ckpt_path)
    env_cfg = copy.deepcopy(bundle.env_config)

    if args.max_steps is not None:
        env_cfg.max_steps = args.max_steps
    if args.action_lag_steps is not None:
        env_cfg.action_lag_steps = args.action_lag_steps
        env_cfg.action_lag_ms = None
    if args.obs_lag_steps is not None:
        env_cfg.obs_lag_steps = args.obs_lag_steps
        env_cfg.obs_lag_ms = None
    if args.obs_noise_std is not None:
        env_cfg.obs_noise_std = args.obs_noise_std

    bundle.normalizer.set_training(False)
    env = DoubleCartPoleEnv(config=env_cfg, normalizer=bundle.normalizer)
    policy = bundle.policy

    obs, _ = env.reset(seed=args.seed)
    policy.reset()
    dt = env.dt

    if args.headless_steps > 0:
        total_ret = 0.0
        for step_idx in range(1, args.headless_steps + 1):
            action = policy.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_ret += float(reward)
            if terminated or truncated:
                print(f"Episode finished at step {step_idx} (return={total_ret:.2f})")
                total_ret = 0.0
                obs, _ = env.reset()
                policy.reset()
        env.close()
        return

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            t0 = time.perf_counter()
            action = policy.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                obs, _ = env.reset()
                policy.reset()

            viewer.sync()
            target_dt = dt / max(args.realtime_scale, 1e-3)
            sleep_s = target_dt - (time.perf_counter() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)

    env.close()


if __name__ == "__main__":
    main()