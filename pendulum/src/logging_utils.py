"""Deterministic seeding, CSV/JSONL metric logging, and standardized policy evaluation."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.algos.base import BasePolicy
from src.config import EnvConfig
from src.env import DoubleCartPoleEnv
from src.normalization import ObservationNormalizer


def set_global_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EpisodeLogger:
    """Structured logger writing evaluation/training rows to both CSV and JSONL."""

    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.run_dir / "metrics.csv"
        self.jsonl_path = self.run_dir / "metrics.jsonl"
        self._fieldnames: list[str] | None = None
        self._jsonl_file = self.jsonl_path.open("a", encoding="utf-8")

    def log(self, record: dict[str, Any]) -> None:
        """Append a single metric record to CSV and JSONL."""
        clean = {
            k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v)
            for k, v in record.items()
        }
        self._jsonl_file.write(json.dumps(clean) + "\n")
        self._jsonl_file.flush()

        write_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
        if self._fieldnames is None:
            self._fieldnames = list(clean.keys())
        else:
            for k in clean:
                if k not in self._fieldnames:
                    self._fieldnames.append(k)

        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(clean)

    def close(self) -> None:
        """Close open file handles."""
        if not self._jsonl_file.closed:
            self._jsonl_file.close()


def evaluate_policy_episodes(
    policy: BasePolicy,
    env_config: EnvConfig,
    normalizer: ObservationNormalizer,
    seeds: list[int],
    reset_options: dict[str, Any] | None = None,
    return_episodes: bool = False,
) -> dict[str, Any]:
    """Evaluate a policy deterministically across fixed episode seeds."""
    prev_training = normalizer.training
    normalizer.set_training(False)

    env = DoubleCartPoleEnv(config=env_config, normalizer=normalizer)
    ep_rows: list[dict[str, Any]] = []

    for seed in seeds:
        policy.reset()
        obs, _ = env.reset(seed=int(seed), options=reset_options)
        ep_return = 0.0
        ep_canonical_return = 0.0
        ep_effort = 0.0
        ep_abs_action_sum = 0.0
        ep_angle_err_sum = 0.0
        ep_max_drift = abs(float(env.get_true_state()[0]))
        steps = 0
        terminated_flag = False

        while True:
            action = policy.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            ep_return += float(reward)
            ep_canonical_return += float(info["canonical_dense_reward"])
            ep_effort += float(info["control_effort"])
            ep_abs_action_sum += abs(float(info["applied_action"]))
            ep_angle_err_sum += float(info["angle_error"])
            ep_max_drift = max(ep_max_drift, float(info["cart_abs_x"]))

            if terminated or truncated:
                terminated_flag = bool(terminated)
                break

        ep_rows.append(
            {
                "seed": int(seed),
                "return": ep_return,
                "canonical_dense_return": ep_canonical_return,
                "survival_steps": steps,
                "survival_time_s": steps * env.dt,
                "survived": float(not terminated_flag),
                "max_cart_drift": ep_max_drift,
                "mean_angle_error": ep_angle_err_sum / max(steps, 1),
                "control_effort": ep_effort,
                "mean_abs_action": ep_abs_action_sum / max(steps, 1),
            }
        )

    env.close()
    normalizer.set_training(prev_training)

    returns = np.array([r["return"] for r in ep_rows], dtype=np.float64)
    canon_returns = np.array([r["canonical_dense_return"] for r in ep_rows], dtype=np.float64)
    surv_steps = np.array([r["survival_steps"] for r in ep_rows], dtype=np.float64)
    surv_times = np.array([r["survival_time_s"] for r in ep_rows], dtype=np.float64)
    survived = np.array([r["survived"] for r in ep_rows], dtype=np.float64)
    drifts = np.array([r["max_cart_drift"] for r in ep_rows], dtype=np.float64)
    angle_errs = np.array([r["mean_angle_error"] for r in ep_rows], dtype=np.float64)
    efforts = np.array([r["control_effort"] for r in ep_rows], dtype=np.float64)
    abs_acts = np.array([r["mean_abs_action"] for r in ep_rows], dtype=np.float64)

    summary: dict[str, Any] = {
        "n_episodes": len(ep_rows),
        "mean_return": float(returns.mean()),
        "std_return": float(returns.std()),
        "mean_canonical_dense_return": float(canon_returns.mean()),
        "std_canonical_dense_return": float(canon_returns.std()),
        "mean_survival_steps": float(surv_steps.mean()),
        "std_survival_steps": float(surv_steps.std()),
        "mean_survival_time_s": float(surv_times.mean()),
        "survival_rate": float(survived.mean()),
        "max_cart_drift": float(drifts.max()),
        "mean_max_cart_drift": float(drifts.mean()),
        "mean_angle_error": float(angle_errs.mean()),
        "mean_control_effort": float(efforts.mean()),
        "mean_abs_action": float(abs_acts.mean()),
    }
    if return_episodes:
        summary["episodes"] = ep_rows
    return summary
