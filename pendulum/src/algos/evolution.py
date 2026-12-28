"""Evolutionary policy optimization baselines: CEM and pure-NumPy CMA-ES."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.algos.base import BasePolicy, LinearPolicy, MLPPolicy, save_checkpoint
from src.algos.lqr import compute_lqr_gain, physical_gain_to_policy_weights
from src.config import TrainConfig
from src.env import DoubleCartPoleEnv
from src.logging_utils import EpisodeLogger, evaluate_policy_episodes, set_global_seed
from src.normalization import ObservationNormalizer

# Heuristic PD weights in physical coordinates [x, dx, th1, dth1, th2, dth2]
DEFAULT_PD_PHYS = np.array([15.0, 12.0, 140.0, 30.0, 90.0, 20.0], dtype=np.float64)


class CMAESOptimizer:
    """Self-contained (mu, lambda)-CMA-ES optimizer (Hansen, 2016) in pure NumPy."""

    def __init__(
        self,
        mean: np.ndarray,
        sigma: float,
        rng: np.random.Generator,
        pop_size: int | None = None,
    ):
        self.mean = np.asarray(mean, dtype=np.float64).copy()
        self.dim = self.mean.size
        self.sigma = float(sigma)
        self.rng = rng

        self.lam = int(pop_size) if pop_size is not None else int(4 + np.floor(3 * np.log(self.dim)))
        self.mu = self.lam // 2
        raw_weights = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights = raw_weights / np.sum(raw_weights)
        self.mu_eff = 1.0 / np.sum(self.weights**2)

        # Adaptation constants
        self.c_c = (4.0 + self.mu_eff / self.dim) / (self.dim + 4.0 + 2.0 * self.mu_eff / self.dim)
        self.c_sigma = (self.mu_eff + 2.0) / (self.dim + self.mu_eff + 5.0)
        self.c_1 = 2.0 / ((self.dim + 1.3) ** 2 + self.mu_eff)
        self.c_mu = min(
            1.0 - self.c_1,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((self.dim + 2.0) ** 2 + self.mu_eff),
        )
        self.d_sigma = 1.0 + 2.0 * max(0.0, np.sqrt((self.mu_eff - 1.0) / (self.dim + 1.0)) - 1.0) + self.c_sigma
        self.chi_n = np.sqrt(self.dim) * (1.0 - 1.0 / (4.0 * self.dim) + 1.0 / (21.0 * (self.dim**2)))

        self.p_c = np.zeros(self.dim, dtype=np.float64)
        self.p_sigma = np.zeros(self.dim, dtype=np.float64)
        self.b_mat = np.eye(self.dim, dtype=np.float64)
        self.d_vec = np.ones(self.dim, dtype=np.float64)
        self.c_mat = np.eye(self.dim, dtype=np.float64)
        self.inv_sqrt_c = np.eye(self.dim, dtype=np.float64)
        self._evals = 0
        self._last_eigen_eval = 0

    def ask(self) -> np.ndarray:
        """Sample a population of shape (lam, dim)."""
        z = self.rng.standard_normal((self.lam, self.dim))
        y = z @ np.diag(self.d_vec) @ self.b_mat.T
        return self.mean[None, :] + self.sigma * y

    def tell(self, population: np.ndarray, scores: np.ndarray) -> None:
        """Update mean, step size, and covariance from fitness scores (higher is better)."""
        self._evals += self.lam
        order = np.argsort(scores)[::-1]
        elites = population[order[: self.mu]]

        old_mean = self.mean.copy()
        self.mean = np.sum(self.weights[:, None] * elites, axis=0)
        y_w = (self.mean - old_mean) / self.sigma

        # Cumulation for step-size control
        c_s_coef = np.sqrt(self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff)
        self.p_sigma = (1.0 - self.c_sigma) * self.p_sigma + c_s_coef * (self.inv_sqrt_c @ y_w)

        norm_p_sigma = float(np.linalg.norm(self.p_sigma))
        thresh = (1.4 + 2.0 / (self.dim + 1.0)) * self.chi_n
        denom = np.sqrt(1.0 - (1.0 - self.c_sigma) ** (2.0 * self._evals / self.lam))
        h_sig = 1.0 if (norm_p_sigma / max(denom, 1e-12)) < thresh else 0.0

        c_c_coef = np.sqrt(self.c_c * (2.0 - self.c_c) * self.mu_eff)
        self.p_c = (1.0 - self.c_c) * self.p_c + h_sig * c_c_coef * y_w

        # Rank-1 and rank-mu covariance updates
        y_elites = (elites - old_mean[None, :]) / self.sigma
        rank_mu = np.zeros((self.dim, self.dim), dtype=np.float64)
        for w_i, y_i in zip(self.weights, y_elites):
            rank_mu += w_i * np.outer(y_i, y_i)

        delta_h = (1.0 - h_sig) * self.c_c * (2.0 - self.c_c)
        self.c_mat = (
            (1.0 - self.c_1 - self.c_mu) * self.c_mat
            + self.c_1 * (np.outer(self.p_c, self.p_c) + delta_h * self.c_mat)
            + self.c_mu * rank_mu
        )
        self.c_mat = 0.5 * (self.c_mat + self.c_mat.T)

        # Step-size adaptation
        self.sigma *= float(np.exp((self.c_sigma / self.d_sigma) * (norm_p_sigma / self.chi_n - 1.0)))
        self.sigma = float(np.clip(self.sigma, 1e-5, 100.0))

        # Periodic eigendecomposition
        update_interval = max(1, int(self.lam / (self.c_1 + self.c_mu) / self.dim / 10.0))
        if self._evals - self._last_eigen_eval >= update_interval:
            self._last_eigen_eval = self._evals
            eigvals, eigvecs = np.linalg.eigh(self.c_mat)
            eigvals = np.maximum(eigvals, 1e-12)
            self.d_vec = np.sqrt(eigvals)
            self.b_mat = eigvecs
            self.inv_sqrt_c = eigvecs @ np.diag(1.0 / self.d_vec) @ eigvecs.T


def _build_initial_policy_and_vector(
    config: TrainConfig,
    normalizer: ObservationNormalizer,
) -> tuple[str, np.ndarray, np.ndarray, tuple[int, ...]]:
    """Construct initial parameter vector and per-dimension std scale."""
    params = config.algo.params
    policy_type = str(params.get("policy_type", "linear")).lower()
    init_mode = str(params.get("init_mode", "lqr")).lower()
    hidden_sizes = tuple(int(h) for h in params.get("hidden_sizes", [32, 32]))
    act_bound = 1.0 if config.env.normalize_action else float(config.env.action_limit)

    if policy_type == "mlp":
        mlp = MLPPolicy(obs_dim=6, hidden_sizes=hidden_sizes, action_bound=act_bound)
        init_vec = mlp.get_flat_params()
        init_std = np.full(init_vec.shape, float(params.get("init_std", 0.25)), dtype=np.float64)
        return policy_type, init_vec, init_std, hidden_sizes

    # Linear policy: 6 weights (+ optional bias if requested; zero-centered physics uses 6)
    if init_mode == "lqr":
        w_phys = compute_lqr_gain(config.env)
        w_init, _ = physical_gain_to_policy_weights(w_phys, config.env, normalizer)
        std_scale = np.maximum(np.abs(w_init) * 0.35, 0.05)
    elif init_mode == "pd":
        w_init, _ = physical_gain_to_policy_weights(DEFAULT_PD_PHYS, config.env, normalizer)
        std_scale = np.maximum(np.abs(w_init) * 0.4, 0.05)
    elif init_mode == "zero":
        w_init = np.zeros(6, dtype=np.float64)
        std_scale = np.full(6, float(params.get("init_std", 0.5)), dtype=np.float64)
    else:
        raise ValueError(f"Unknown init_mode '{init_mode}'. Expected 'lqr', 'pd', or 'zero'.")

    if "init_std" in params and init_mode == "zero":
        std_scale = np.full(6, float(params["init_std"]), dtype=np.float64)
    elif "init_std_scale" in params:
        std_scale = std_scale * float(params["init_std_scale"])

    return policy_type, w_init, std_scale, hidden_sizes


def _vector_to_policy(
    vec: np.ndarray,
    policy_type: str,
    hidden_sizes: tuple[int, ...],
    act_bound: float,
    algo_name: str,
) -> BasePolicy:
    if policy_type == "mlp":
        policy = MLPPolicy(obs_dim=6, hidden_sizes=hidden_sizes, action_bound=act_bound, algo_name=algo_name)
        policy.set_flat_params(vec)
        return policy
    return LinearPolicy(weights=vec, bias=0.0, action_bound=act_bound, algo_name=algo_name)


def _evaluate_candidate(
    env: DoubleCartPoleEnv,
    policy: BasePolicy,
    seeds: list[int],
) -> tuple[float, int]:
    """Run candidate across ``seeds`` and return (mean_return, total_steps)."""
    total_return = 0.0
    total_steps = 0
    for s in seeds:
        policy.reset()
        obs, _ = env.reset(seed=s)
        ep_ret = 0.0
        while True:
            act = policy.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(act)
            ep_ret += float(reward)
            total_steps += 1
            if terminated or truncated:
                break
        total_return += ep_ret
    return total_return / max(len(seeds), 1), total_steps


def _run_evolution(config: TrainConfig, run_dir: Path, algo_name: str) -> dict[str, Any]:
    set_global_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    params = config.algo.params

    generations = int(params.get("generations", 30))
    pop_size = int(params.get("pop_size", 24))
    n_elite = max(2, int(params.get("n_elite", max(4, pop_size // 4))))
    n_rollouts = int(params.get("n_rollouts", 4))
    min_std = float(params.get("min_std", 1e-3))
    eval_interval = int(params.get("eval_interval", 5))

    normalizer = ObservationNormalizer(mode=config.env.obs_norm_mode, obs_dim=6)
    normalizer.set_training(False)  # Keep stationary normalization across candidate evaluations
    env = DoubleCartPoleEnv(config=config.env, normalizer=normalizer)
    act_bound = 1.0 if config.env.normalize_action else float(config.env.action_limit)

    policy_type, mean, std, hidden_sizes = _build_initial_policy_and_vector(config, normalizer)
    eval_seeds = [config.eval_seed_offset + i for i in range(config.eval_episodes)]

    cma_opt: CMAESOptimizer | None = None
    if algo_name == "cmaes":
        sigma0 = float(params.get("sigma0", np.mean(std)))
        # Scale coordinates by std if linear, or run directly with sigma0
        cma_opt = CMAESOptimizer(mean=mean, sigma=sigma0, rng=rng, pop_size=pop_size)

    logger = EpisodeLogger(run_dir)
    best_score = -np.inf
    best_vec = mean.copy()
    best_metrics: dict[str, Any] = {}
    total_env_steps = 0

    for gen in range(1, generations + 1):
        gen_seeds = [int(config.seed * 10000 + gen * 100 + i) for i in range(n_rollouts)]
        if algo_name == "cem":
            pop = mean[None, :] + rng.standard_normal((pop_size, mean.size)) * std[None, :]
        else:
            assert cma_opt is not None
            pop = cma_opt.ask()

        scores = np.empty(pop.shape[0], dtype=np.float64)
        for idx, cand in enumerate(pop):
            cand_policy = _vector_to_policy(cand, policy_type, hidden_sizes, act_bound, algo_name)
            score, steps_used = _evaluate_candidate(env, cand_policy, gen_seeds)
            scores[idx] = score
            total_env_steps += steps_used

        if algo_name == "cem":
            elite_idx = np.argsort(scores)[-n_elite:]
            elites = pop[elite_idx]
            mean = elites.mean(axis=0)
            std = np.maximum(elites.std(axis=0), min_std)
        else:
            assert cma_opt is not None
            cma_opt.tell(pop, scores)
            mean = cma_opt.mean.copy()

        gen_best_idx = int(np.argmax(scores))
        if scores[gen_best_idx] > best_score:
            best_score = float(scores[gen_best_idx])
            best_vec = pop[gen_best_idx].copy()

        if gen == 1 or gen % eval_interval == 0 or gen == generations:
            cand_eval_policy = _vector_to_policy(best_vec, policy_type, hidden_sizes, act_bound, algo_name)
            eval_metrics = evaluate_policy_episodes(
                policy=cand_eval_policy,
                env_config=config.env,
                normalizer=normalizer,
                seeds=eval_seeds,
            )
            eval_metrics["iteration"] = gen
            eval_metrics["timesteps"] = total_env_steps
            eval_metrics["train_pop_mean_return"] = float(scores.mean())
            eval_metrics["train_pop_best_return"] = float(scores.max())
            logger.log(eval_metrics)
            if not best_metrics or eval_metrics["mean_return"] >= best_metrics["mean_return"]:
                best_metrics = eval_metrics
                best_ckpt_policy = _vector_to_policy(best_vec, policy_type, hidden_sizes, act_bound, algo_name)
                save_checkpoint(
                    directory=run_dir / "best_model",
                    policy=best_ckpt_policy,
                    train_config=config,
                    normalizer=normalizer,
                    metrics=best_metrics,
                )

    logger.close()
    env.close()

    return {
        "algo": algo_name,
        "checkpoint_dir": str(run_dir / "best_model"),
        "best_metrics": best_metrics,
        "total_env_steps": total_env_steps,
    }


def train_cem(config: TrainConfig, run_dir: Path) -> dict[str, Any]:
    """Train a policy using Cross-Entropy Method (CEM)."""
    return _run_evolution(config, run_dir, algo_name="cem")


def train_cmaes(config: TrainConfig, run_dir: Path) -> dict[str, Any]:
    """Train a policy using Covariance Matrix Adaptation Evolution Strategy (CMA-ES)."""
    return _run_evolution(config, run_dir, algo_name="cmaes")
