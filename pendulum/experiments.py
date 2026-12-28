"""Automated multi-seed ablation runner across lag values, reward functions, and algorithms."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.algos import train_algorithm
from src.config import AlgoConfig, ExperimentConfig, TrainConfig, load_experiment_config, save_config
from src.plotting import plot_learning_curves


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run automated ablations across lag, reward, and algorithms.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML/JSON ExperimentConfig.")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--lags", type=int, nargs="+", default=None, help="Action lag steps to sweep.")
    parser.add_argument("--rewards", type=str, nargs="+", default=None, help="Reward functions to sweep.")
    parser.add_argument("--algos", type=str, nargs="+", default=None, help="Algorithms to sweep.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Random seeds per condition.")
    parser.add_argument("--quick", action="store_true", help="Use reduced training budgets for rapid smoke ablation.")
    return parser.parse_args(argv)


def _default_algos(quick: bool = False) -> list[AlgoConfig]:
    if quick:
        return [
            AlgoConfig(name="lqr", params={}),
            AlgoConfig(name="cem", params={"generations": 6, "pop_size": 12, "n_elite": 4, "n_rollouts": 2}),
            AlgoConfig(name="cmaes", params={"generations": 6, "pop_size": 12, "n_rollouts": 2}),
            AlgoConfig(name="ppo", params={"total_timesteps": 4096, "n_steps": 256, "eval_freq": 2048}),
            AlgoConfig(name="sac", params={"total_timesteps": 3000, "learning_starts": 200, "eval_freq": 1500}),
        ]
    return [
        AlgoConfig(name="lqr", params={}),
        AlgoConfig(name="cem", params={"generations": 25, "pop_size": 24, "n_elite": 6, "n_rollouts": 4}),
        AlgoConfig(name="cmaes", params={"generations": 25, "pop_size": 24, "n_rollouts": 4}),
        AlgoConfig(name="ppo", params={"total_timesteps": 50000, "eval_freq": 5000}),
        AlgoConfig(name="sac", params={"total_timesteps": 30000, "eval_freq": 3000}),
    ]


def run_ablation_suite(exp_cfg: ExperimentConfig) -> pd.DataFrame:
    """Execute the full Cartesian ablation matrix and aggregate results."""
    out_dir = Path(exp_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(exp_cfg, out_dir / "experiment_config.yaml")

    rows: list[dict[str, Any]] = []
    curve_frames: list[pd.DataFrame] = []

    total_runs = len(exp_cfg.algos) * len(exp_cfg.reward_types) * len(exp_cfg.lag_steps) * len(exp_cfg.seeds)
    run_idx = 0

    for algo_cfg in exp_cfg.algos:
        for reward_type in exp_cfg.reward_types:
            for lag_k in exp_cfg.lag_steps:
                for seed in exp_cfg.seeds:
                    run_idx += 1
                    env_cfg = copy.deepcopy(exp_cfg.base_env)
                    env_cfg.action_lag_steps = int(lag_k)
                    env_cfg.action_lag_ms = None
                    env_cfg.reward_type = str(reward_type)

                    run_dir = out_dir / algo_cfg.name / reward_type / f"lag_{lag_k}" / f"seed_{seed}"
                    run_dir.mkdir(parents=True, exist_ok=True)

                    train_cfg = TrainConfig(
                        seed=int(seed),
                        output_dir=str(out_dir),
                        run_name=f"{algo_cfg.name}/{reward_type}/lag_{lag_k}/seed_{seed}",
                        n_envs=exp_cfg.n_envs,
                        eval_episodes=exp_cfg.eval_episodes,
                        eval_seed_offset=exp_cfg.eval_seed_offset,
                        env=env_cfg,
                        algo=copy.deepcopy(algo_cfg),
                    )
                    save_config(train_cfg, run_dir / "config.yaml")

                    print(
                        f"[{run_idx}/{total_runs}] Running algo={algo_cfg.name} reward={reward_type} "
                        f"lag={lag_k} seed={seed}"
                    )
                    res = train_algorithm(train_cfg, run_dir)
                    (run_dir / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

                    bm = dict(res.get("best_metrics", {}))
                    bm.update(
                        {
                            "algo": algo_cfg.name,
                            "reward_type": reward_type,
                            "action_lag_steps": int(lag_k),
                            "seed": int(seed),
                            "checkpoint_dir": res["checkpoint_dir"],
                        }
                    )
                    rows.append(bm)

                    metrics_csv = run_dir / "metrics.csv"
                    if metrics_csv.exists():
                        mdf = pd.read_csv(metrics_csv)
                        mdf["algo"] = algo_cfg.name
                        mdf["reward_type"] = reward_type
                        mdf["action_lag_steps"] = int(lag_k)
                        mdf["seed"] = int(seed)
                        curve_frames.append(mdf)

    results_df = pd.DataFrame(rows)
    results_df.to_csv(out_dir / "ablation_results.csv", index=False)

    if not results_df.empty:
        summary_df = (
            results_df.groupby(["algo", "reward_type", "action_lag_steps"], as_index=False)
            .agg(
                mean_return=("mean_return", "mean"),
                mean_canonical_dense_return=("mean_canonical_dense_return", "mean"),
                mean_survival_steps=("mean_survival_steps", "mean"),
                survival_rate=("survival_rate", "mean"),
                max_cart_drift=("max_cart_drift", "max"),
                mean_angle_error=("mean_angle_error", "mean"),
                mean_control_effort=("mean_control_effort", "mean"),
            )
            .sort_values(["action_lag_steps", "reward_type", "mean_canonical_dense_return"], ascending=[True, True, False])
        )
        summary_df.to_csv(out_dir / "ablation_summary.csv", index=False)
        print("\n=== Ablation Summary ===")
        print(summary_df.to_string(index=False))

    if curve_frames:
        all_curves = pd.concat(curve_frames, ignore_index=True)
        all_curves.to_csv(out_dir / "all_learning_curves.csv", index=False)
        plot_learning_curves(all_curves, out_dir / "learning_curves.png")

    return results_df


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    exp_cfg = load_experiment_config(args.config) if args.config else ExperimentConfig()
    if args.output_dir is not None:
        exp_cfg.output_dir = args.output_dir
    if args.lags is not None:
        exp_cfg.lag_steps = args.lags
    if args.rewards is not None:
        exp_cfg.reward_types = args.rewards
    if args.seeds is not None:
        exp_cfg.seeds = args.seeds

    if args.algos is not None:
        defaults = {a.name: a for a in _default_algos(quick=args.quick)}
        exp_cfg.algos = [defaults[name] if name in defaults else AlgoConfig(name=name) for name in args.algos]
    elif not exp_cfg.algos:
        exp_cfg.algos = _default_algos(quick=args.quick)
    elif args.quick:
        defaults = {a.name: a for a in _default_algos(quick=True)}
        exp_cfg.algos = [defaults.get(a.name, a) for a in exp_cfg.algos]

    run_ablation_suite(exp_cfg)


if __name__ == "__main__":
    main()
