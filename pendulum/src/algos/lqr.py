"""Linearization of the MuJoCo Double Cart-Pole dynamics and discrete-time LQR solver."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from src.algos.base import LinearPolicy, save_checkpoint
from src.config import EnvConfig, TrainConfig
from src.env import DoubleCartPoleEnv
from src.logging_utils import EpisodeLogger, evaluate_policy_episodes, set_global_seed
from src.normalization import ObservationNormalizer


def linearize_mujoco_discrete(
    env_config: EnvConfig,
    eps_state: float = 1e-5,
    eps_ctrl: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute discrete-time linearized matrices (A, B) around upright equilibrium x=0, u=0."""
    env = DoubleCartPoleEnv(config=env_config)

    def step_dynamics(state: np.ndarray, ctrl_phys: float) -> np.ndarray:
        mujoco.mj_resetData(env.model, env.data)
        env.data.qpos[env.q_slider] = state[0]
        env.data.qvel[env.d_slider] = state[1]
        env.data.qpos[env.q_h1] = state[2]
        env.data.qvel[env.d_h1] = state[3]
        env.data.qpos[env.q_h2] = state[4]
        env.data.qvel[env.d_h2] = state[5]
        mujoco.mj_forward(env.model, env.data)
        env.data.ctrl[0] = float(np.clip(ctrl_phys, -env_config.action_limit, env_config.action_limit))
        for _ in range(env_config.frame_skip):
            mujoco.mj_step(env.model, env.data)
        return env.get_true_state()

    a_mat = np.zeros((6, 6), dtype=np.float64)
    x_eq = np.zeros(6, dtype=np.float64)
    for i in range(6):
        dx = np.zeros(6, dtype=np.float64)
        dx[i] = eps_state
        x_plus = step_dynamics(x_eq + dx, 0.0)
        x_minus = step_dynamics(x_eq - dx, 0.0)
        a_mat[:, i] = (x_plus - x_minus) / (2.0 * eps_state)

    b_mat = np.zeros((6, 1), dtype=np.float64)
    u_plus = step_dynamics(x_eq, eps_ctrl)
    u_minus = step_dynamics(x_eq, -eps_ctrl)
    b_mat[:, 0] = (u_plus - u_minus) / (2.0 * eps_ctrl)
    return a_mat, b_mat


def solve_dare(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    q_mat: np.ndarray,
    r_mat: np.ndarray,
    max_iters: int = 2000,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the Discrete-time Algebraic Riccati Equation via value iteration."""
    p = q_mat.copy()
    for _ in range(max_iters):
        bt_p = b_mat.T @ p
        denom = r_mat + bt_p @ b_mat
        gain_term = np.linalg.solve(denom, bt_p @ a_mat)
        p_next = q_mat + a_mat.T @ p @ a_mat - a_mat.T @ p @ b_mat @ gain_term
        p_next = 0.5 * (p_next + p_next.T)
        if np.max(np.abs(p_next - p)) < tol:
            p = p_next
            break
        p = p_next
    k_mat = np.linalg.solve(r_mat + b_mat.T @ p @ b_mat, b_mat.T @ p @ a_mat)
    return k_mat, p


def compute_lqr_gain(
    env_config: EnvConfig,
    q_diag: tuple[float, ...] | list[float] = (1.0, 0.5, 25.0, 1.5, 35.0, 1.5),
    r_val: float = 1e-3,
) -> np.ndarray:
    """Compute physical feedback gain vector w_phys such that u_phys = w_phys @ x_phys."""
    a_mat, b_mat = linearize_mujoco_discrete(env_config)
    q_mat = np.diag(np.asarray(q_diag, dtype=np.float64))
    r_mat = np.array([[float(r_val)]], dtype=np.float64)
    k_mat, _ = solve_dare(a_mat, b_mat, q_mat, r_mat)
    # Optimal control is u = -K x
    return -k_mat.reshape(6)


def physical_gain_to_policy_weights(
    w_phys: np.ndarray,
    env_config: EnvConfig,
    normalizer: ObservationNormalizer,
) -> tuple[np.ndarray, float]:
    """Transform physical state gain w_phys into normalized observation/action coordinates."""
    std = normalizer.std
    offset = normalizer.offset
    act_scale = float(env_config.action_limit) if env_config.normalize_action else 1.0
    w_policy = (w_phys * std) / act_scale
    b_policy = float((w_phys @ offset) / act_scale)
    return w_policy, b_policy


def train_lqr(config: TrainConfig, run_dir: Path) -> dict[str, Any]:
    """Synthesize discrete-time LQR policy, evaluate, log, and save checkpoint."""
    set_global_seed(config.seed)
    params = config.algo.params
    q_diag = params.get("q_diag", [1.0, 0.5, 25.0, 1.5, 35.0, 1.5])
    r_val = float(params.get("r_u", 1e-3))

    normalizer = ObservationNormalizer(mode=config.env.obs_norm_mode, obs_dim=6)
    if normalizer.mode == "running":
        # Collect brief rollout stats for running normalizer consistency if requested
        probe_env = DoubleCartPoleEnv(config=config.env, normalizer=normalizer)
        for i in range(5):
            probe_env.reset(seed=config.seed + i)
        normalizer.set_training(False)

    w_phys = compute_lqr_gain(config.env, q_diag=q_diag, r_val=r_val)
    w_policy, b_policy = physical_gain_to_policy_weights(w_phys, config.env, normalizer)
    act_bound = 1.0 if config.env.normalize_action else float(config.env.action_limit)

    policy = LinearPolicy(weights=w_policy, bias=b_policy, action_bound=act_bound, algo_name="lqr")

    eval_seeds = [config.eval_seed_offset + i for i in range(config.eval_episodes)]
    eval_metrics = evaluate_policy_episodes(
        policy=policy,
        env_config=config.env,
        normalizer=normalizer,
        seeds=eval_seeds,
    )
    eval_metrics["iteration"] = 1
    eval_metrics["timesteps"] = 0

    logger = EpisodeLogger(run_dir)
    logger.log(eval_metrics)
    logger.close()

    ckpt_dir = save_checkpoint(
        directory=run_dir / "best_model",
        policy=policy,
        train_config=config,
        normalizer=normalizer,
        metrics=eval_metrics,
    )

    return {
        "algo": "lqr",
        "checkpoint_dir": str(ckpt_dir),
        "best_metrics": eval_metrics,
        "w_phys": w_phys.tolist(),
    }
