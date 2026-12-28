"""Automated evaluation suite across held-out initial states and lag settings."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import pandas as pd

from src.algos import load_checkpoint
from src.logging_utils import evaluate_policy_episodes
from src.plotting import plot_lag_degradation, plot_learning_curves


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate checkpoints across held-out states and lag sweeps.")
    parser.add_argument("--checkpoints", type=str, nargs="*", default=[], help="Checkpoint dirs or .npy files.")
    parser.add_argument("--experiment-dir", type=str, default=None, help="Root dir to discover best_model checkpoints.")
    parser.add_argument("--output-dir", type=str, default="eval_results")
    parser.add_argument("--lags", type=int, nargs="+", default=[0, 1, 2, 5, 10])
    parser.add_argument("--n-episodes", type=int, default=20)
    parser.add_argument("--seed-offset", type=int, default=50000)
    parser.add_argument("--heldout-vel", type=float, default=0.15, help="Held-out initial velocity range.")
    parser.add_argument("--heldout-angle-scale", type=float, default=1.25, help="Multiplier on initial pole angles.")
    return parser.parse_args(argv)


def discover_checkpoints(checkpoints: list[str], experiment_dir: str | None) -> list[Path]:
    """Collect valid checkpoint directories or legacy .npy files."""
    found: list[Path] = []
    for item in checkpoints:
        p = Path(item)
        if p.exists():
            found.append(p)
    if experiment_dir is not None:
        root = Path(experiment_dir)
        for manifest in sorted(root.rglob("checkpoint.json")):
            found.append(manifest.parent)
    # Deduplicate while preserving order
    unique: list[Path] = []
    seen: set[Path] = set()
    for p in found:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def run_evaluation_suite(
    checkpoint_paths: list[Path],
    output_dir: str | Path,
    lag_sweep: list[int],
    n_episodes: int = 20,
    seed_offset: int = 50000,
    heldout_vel: float = 0.15,
    heldout_angle_scale: float = 1.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate checkpoints across held-out initial conditions and action lags."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    eval_seeds = [seed_offset + i for i in range(n_episodes)]

    detailed_rows: list[dict[str, Any]] = []
    curve_frames: list[pd.DataFrame] = []

    for ckpt_path in checkpoint_paths:
        bundle = load_checkpoint(ckpt_path)
        train_lag = bundle.env_config.resolved_action_lag_steps
        train_reward = bundle.env_config.reward_type
        algo_name = bundle.algo_config.name

        # Collect training curve if metrics.csv sits in the parent run directory
        metrics_csv = ckpt_path.parent / "metrics.csv"
        if metrics_csv.exists():
            mdf = pd.read_csv(metrics_csv)
            mdf["algo"] = algo_name
            mdf["reward_type"] = train_reward
            mdf["action_lag_steps"] = train_lag
            curve_frames.append(mdf)

        reset_options = {
            "init_x_range": bundle.env_config.init_x_range * heldout_angle_scale,
            "init_th1_range": bundle.env_config.init_th1_range * heldout_angle_scale,
            "init_th2_range": bundle.env_config.init_th2_range * heldout_angle_scale,
            "init_vel_range": heldout_vel,
        }

        for eval_lag in lag_sweep:
            eval_env_cfg = copy.deepcopy(bundle.env_config)
            eval_env_cfg.action_lag_steps = int(eval_lag)
            eval_env_cfg.action_lag_ms = None

            metrics = evaluate_policy_episodes(
                policy=bundle.policy,
                env_config=eval_env_cfg,
                normalizer=bundle.normalizer,
                seeds=eval_seeds,
                reset_options=reset_options,
            )
            detailed_rows.append(
                {
                    "checkpoint": str(ckpt_path),
                    "algo": algo_name,
                    "train_reward": train_reward,
                    "train_lag_steps": train_lag,
                    "eval_lag_steps": int(eval_lag),
                    **metrics,
                }
            )

    detailed_df = pd.DataFrame(detailed_rows)
    detailed_df.to_csv(out / "eval_detailed.csv", index=False)

    if detailed_df.empty:
        return detailed_df, pd.DataFrame()

    summary_df = (
        detailed_df.groupby(["algo", "train_reward", "train_lag_steps", "eval_lag_steps"], as_index=False)
        .agg(
            mean_survival_steps=("mean_survival_steps", "mean"),
            survival_rate=("survival_rate", "mean"),
            mean_canonical_dense_return=("mean_canonical_dense_return", "mean"),
            max_cart_drift=("max_cart_drift", "max"),
            mean_angle_error=("mean_angle_error", "mean"),
            mean_control_effort=("mean_control_effort", "mean"),
        )
        .sort_values(["eval_lag_steps", "mean_canonical_dense_return"], ascending=[True, False])
    )
    summary_df.to_csv(out / "eval_summary.csv", index=False)

    plot_lag_degradation(detailed_df, out / "lag_degradation.png")
    if curve_frames:
        plot_learning_curves(pd.concat(curve_frames, ignore_index=True), out / "learning_curves.png")

    print("\n=== Held-Out Evaluation Summary ===")
    print(summary_df.to_string(index=False))
    return detailed_df, summary_df


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    ckpts = discover_checkpoints(args.checkpoints, args.experiment_dir)
    if not ckpts:
        raise SystemExit("No checkpoints found. Pass --checkpoints or --experiment-dir.")
    run_evaluation_suite(
        checkpoint_paths=ckpts,
        output_dir=args.output_dir,
        lag_sweep=args.lags,
        n_episodes=args.n_episodes,
        seed_offset=args.seed_offset,
        heldout_vel=args.heldout_vel,
        heldout_angle_scale=args.heldout_angle_scale,
    )


if __name__ == "__main__":
    main()
