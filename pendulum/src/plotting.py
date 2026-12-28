"""Plotting utilities for learning curves and latency-degradation analysis."""

from __future__ import annotations

import os
from pathlib import Path

# Ensure matplotlib uses a writable cache directory in headless/sandbox environments
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = "/tmp/pendulum_matplotlib"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_learning_curves(metrics_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Plot mean return and survival steps over training steps/iterations grouped by algo."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if metrics_df.empty:
        return out

    x_col = "timesteps" if "timesteps" in metrics_df.columns and metrics_df["timesteps"].max() > 0 else "iteration"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)

    group_cols = [c for c in ["algo", "reward_type", "action_lag_steps"] if c in metrics_df.columns]
    if not group_cols:
        metrics_df = metrics_df.copy()
        metrics_df["run"] = "run"
        group_cols = ["run"]

    for key, sub_df in metrics_df.groupby(group_cols):
        label = " | ".join(str(k) for k in (key if isinstance(key, tuple) else (key,)))
        agg = sub_df.groupby(x_col, as_index=False).agg(
            ret_mean=("mean_canonical_dense_return", "mean"),
            ret_std=("mean_canonical_dense_return", "std"),
            surv_mean=("mean_survival_steps", "mean"),
            surv_std=("mean_survival_steps", "std"),
        ).fillna(0.0)

        axes[0].plot(agg[x_col], agg["ret_mean"], marker="o", markersize=3, label=label)
        axes[0].fill_between(
            agg[x_col],
            agg["ret_mean"] - agg["ret_std"],
            agg["ret_mean"] + agg["ret_std"],
            alpha=0.18,
        )

        axes[1].plot(agg[x_col], agg["surv_mean"], marker="o", markersize=3, label=label)
        axes[1].fill_between(
            agg[x_col],
            agg["surv_mean"] - agg["surv_std"],
            agg["surv_mean"] + agg["surv_std"],
            alpha=0.18,
        )

    axes[0].set_title("Canonical Return vs Training Progress")
    axes[0].set_xlabel(x_col.capitalize())
    axes[0].set_ylabel("Mean Canonical Dense Return")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Survival Steps vs Training Progress")
    axes[1].set_xlabel(x_col.capitalize())
    axes[1].set_ylabel("Mean Survival Steps")
    axes[1].grid(True, alpha=0.3)

    if len(axes[0].get_lines()) <= 12:
        axes[1].legend(loc="best", fontsize=8)

    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_lag_degradation(eval_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Plot survival rate/steps and canonical return across evaluated action-lag steps."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if eval_df.empty:
        return out

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)

    group_cols = [c for c in ["algo", "train_reward", "train_lag_steps"] if c in eval_df.columns]
    if not group_cols:
        eval_df = eval_df.copy()
        eval_df["policy"] = "policy"
        group_cols = ["policy"]

    for key, sub_df in eval_df.groupby(group_cols):
        label = " | ".join(str(k) for k in (key if isinstance(key, tuple) else (key,)))
        agg = (
            sub_df.groupby("eval_lag_steps", as_index=False)
            .agg(
                surv_mean=("mean_survival_steps", "mean"),
                surv_std=("mean_survival_steps", "std"),
                ret_mean=("mean_canonical_dense_return", "mean"),
                ret_std=("mean_canonical_dense_return", "std"),
                ang_mean=("mean_angle_error", "mean"),
                ang_std=("mean_angle_error", "std"),
            )
            .fillna(0.0)
            .sort_values("eval_lag_steps")
        )

        x = agg["eval_lag_steps"]
        axes[0].errorbar(x, agg["surv_mean"], yerr=agg["surv_std"], marker="o", capsize=3, label=label)
        axes[1].errorbar(x, agg["ret_mean"], yerr=agg["ret_std"], marker="o", capsize=3, label=label)
        axes[2].errorbar(x, agg["ang_mean"], yerr=agg["ang_std"], marker="o", capsize=3, label=label)

    axes[0].set_title("Survival vs Control Lag")
    axes[0].set_xlabel("Action Lag (control steps)")
    axes[0].set_ylabel("Mean Survival Steps")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Canonical Return vs Control Lag")
    axes[1].set_xlabel("Action Lag (control steps)")
    axes[1].set_ylabel("Mean Canonical Dense Return")
    axes[1].grid(True, alpha=0.3)

    axes[2].set_title("Mean Angle Error vs Control Lag")
    axes[2].set_xlabel("Action Lag (control steps)")
    axes[2].set_ylabel("Mean |th1| + |th2| (rad)")
    axes[2].grid(True, alpha=0.3)

    if len(axes[0].get_lines()) <= 15:
        axes[0].legend(loc="best", fontsize=8)

    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
