"""Single-run CLI and config-driven training entrypoint for Double Cart-Pole control & RL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.algos import train_algorithm
from src.config import TrainConfig, load_train_config, save_config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Double Cart-Pole controller or RL agent.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML/JSON TrainConfig file.")
    parser.add_argument("--algo", type=str, default=None, choices=["lqr", "cem", "cmaes", "ppo", "sac"])
    parser.add_argument("--reward", type=str, default=None, choices=["dense", "sparse_energy", "lqr"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)

    # Environment & lag parameters
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--frame-skip", type=int, default=None)
    parser.add_argument("--action-lag-steps", type=int, default=None)
    parser.add_argument("--action-lag-ms", type=float, default=None)
    parser.add_argument("--obs-lag-steps", type=int, default=None)
    parser.add_argument("--obs-lag-ms", type=float, default=None)
    parser.add_argument("--obs-noise-std", type=float, default=None)
    parser.add_argument("--obs-norm-mode", type=str, default=None, choices=["physical", "running", "none"])

    # Algorithm hyperparameters
    parser.add_argument("--generations", type=int, default=None, help="Evolutionary generations (cem/cmaes).")
    parser.add_argument("--pop-size", type=int, default=None, help="Population size (cem/cmaes).")
    parser.add_argument("--init-mode", type=str, default=None, choices=["lqr", "pd", "zero"])
    parser.add_argument("--policy-type", type=str, default=None, choices=["linear", "mlp"])
    parser.add_argument("--total-timesteps", type=int, default=None, help="Total timesteps (ppo/sac).")
    parser.add_argument("--n-envs", type=int, default=None, help="Vectorized envs (ppo/sac).")
    parser.add_argument("--eval-episodes", type=int, default=None)
    return parser.parse_args(argv)


def build_config_from_args(args: argparse.Namespace) -> TrainConfig:
    cfg = load_train_config(args.config) if args.config else TrainConfig()

    if args.algo is not None:
        cfg.algo.name = args.algo
    if args.reward is not None:
        cfg.env.reward_type = args.reward
    if args.seed is not None:
        cfg.seed = args.seed
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.run_name is not None:
        cfg.run_name = args.run_name
    if args.max_steps is not None:
        cfg.env.max_steps = args.max_steps
    if args.frame_skip is not None:
        cfg.env.frame_skip = args.frame_skip
    if args.action_lag_steps is not None:
        cfg.env.action_lag_steps = args.action_lag_steps
        cfg.env.action_lag_ms = None
    if args.action_lag_ms is not None:
        cfg.env.action_lag_ms = args.action_lag_ms
    if args.obs_lag_steps is not None:
        cfg.env.obs_lag_steps = args.obs_lag_steps
        cfg.env.obs_lag_ms = None
    if args.obs_lag_ms is not None:
        cfg.env.obs_lag_ms = args.obs_lag_ms
    if args.obs_noise_std is not None:
        cfg.env.obs_noise_std = args.obs_noise_std
    if args.obs_norm_mode is not None:
        cfg.env.obs_norm_mode = args.obs_norm_mode
    if args.n_envs is not None:
        cfg.n_envs = args.n_envs
    if args.eval_episodes is not None:
        cfg.eval_episodes = args.eval_episodes

    algo_params: dict[str, Any] = dict(cfg.algo.params)
    if args.generations is not None:
        algo_params["generations"] = args.generations
    if args.pop_size is not None:
        algo_params["pop_size"] = args.pop_size
    if args.init_mode is not None:
        algo_params["init_mode"] = args.init_mode
    if args.policy_type is not None:
        algo_params["policy_type"] = args.policy_type
    if args.total_timesteps is not None:
        algo_params["total_timesteps"] = args.total_timesteps
    cfg.algo.params = algo_params

    return cfg


def run_training(cfg: TrainConfig) -> dict[str, Any]:
    """Execute one training run and persist resolved config + summary."""
    run_name = cfg.run_name or (
        f"{cfg.algo.name}_{cfg.env.reward_type}_lag{cfg.env.resolved_action_lag_steps}_seed{cfg.seed}"
    )
    run_dir = Path(cfg.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")

    result = train_algorithm(cfg, run_dir)
    (run_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = build_config_from_args(args)
    result = run_training(cfg)
    bm = result.get("best_metrics", {})
    print(
        f"[{result['algo']}] lag={cfg.env.resolved_action_lag_steps} reward={cfg.env.reward_type} "
        f"seed={cfg.seed} | return={bm.get('mean_return', float('nan')):.2f} "
        f"| surv_steps={bm.get('mean_survival_steps', float('nan')):.1f} "
        f"| max_drift={bm.get('max_cart_drift', float('nan')):.3f} "
        f"| ckpt={result['checkpoint_dir']}"
    )


if __name__ == "__main__":
    main()
