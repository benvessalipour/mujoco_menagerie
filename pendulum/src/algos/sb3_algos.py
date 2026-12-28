"""Vectorized, deterministically seeded PPO and SAC trainers built on stable-baselines3."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from src.algos.base import BasePolicy, save_checkpoint
from src.config import TrainConfig
from src.env import DoubleCartPoleEnv
from src.logging_utils import EpisodeLogger, evaluate_policy_episodes, set_global_seed
from src.normalization import ObservationNormalizer


class SB3PolicyAdapter(BasePolicy):
    """Wraps a trained Stable-Baselines3 PPO or SAC model under BasePolicy."""

    def __init__(self, model: PPO | SAC, algo_name: str):
        self.model = model
        self.algo_name = algo_name

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        obs_arr = np.asarray(obs, dtype=np.float32)
        action, _ = self.model.predict(obs_arr, deterministic=deterministic)
        return np.asarray(action, dtype=np.float32).reshape(1)

    def save_weights(self, directory: Path) -> str:
        filename = f"{self.algo_name}_model.zip"
        self.model.save(str(directory / filename))
        return filename

    @classmethod
    def from_weights_file(cls, path: Path, algo_name: str) -> "SB3PolicyAdapter":
        algo_key = algo_name.lower().strip()
        if algo_key == "ppo":
            model: PPO | SAC = PPO.load(str(path), device="cpu")
        elif algo_key == "sac":
            model = SAC.load(str(path), device="cpu")
        else:
            raise ValueError(f"Unsupported SB3 algo_name '{algo_name}'")
        return cls(model=model, algo_name=algo_key)


class BenchmarkEvalCallback(BaseCallback):
    """Periodic deterministic evaluation callback that logs metrics and saves the best checkpoint."""

    def __init__(
        self,
        train_config: TrainConfig,
        normalizer: ObservationNormalizer,
        run_dir: Path,
        episode_logger: EpisodeLogger,
        eval_freq: int,
        algo_name: str,
    ):
        super().__init__(verbose=0)
        self.train_config = train_config
        self.normalizer = normalizer
        self.run_dir = run_dir
        self.episode_logger = episode_logger
        self.eval_freq = max(1, int(eval_freq))
        self.algo_name = algo_name
        self.eval_seeds = [train_config.eval_seed_offset + i for i in range(train_config.eval_episodes)]
        self.best_mean_return = -np.inf
        self.best_metrics: dict[str, Any] = {}
        self._last_eval_step = -self.eval_freq
        self._eval_idx = 0

    def _run_eval(self) -> None:
        self._eval_idx += 1
        prev_training = self.normalizer.training
        self.normalizer.set_training(False)

        policy = SB3PolicyAdapter(self.model, algo_name=self.algo_name)  # type: ignore[arg-type]
        metrics = evaluate_policy_episodes(
            policy=policy,
            env_config=self.train_config.env,
            normalizer=self.normalizer,
            seeds=self.eval_seeds,
        )
        metrics["iteration"] = self._eval_idx
        metrics["timesteps"] = int(self.num_timesteps)
        self.episode_logger.log(metrics)

        if metrics["mean_return"] >= self.best_mean_return:
            self.best_mean_return = float(metrics["mean_return"])
            self.best_metrics = metrics
            save_checkpoint(
                directory=self.run_dir / "best_model",
                policy=policy,
                train_config=self.train_config,
                normalizer=self.normalizer,
                metrics=metrics,
            )

        self.normalizer.set_training(prev_training)

    def _on_training_start(self) -> None:
        self._run_eval()
        self._last_eval_step = int(self.num_timesteps)

    def _on_step(self) -> bool:
        if int(self.num_timesteps) - self._last_eval_step >= self.eval_freq:
            self._run_eval()
            self._last_eval_step = int(self.num_timesteps)
        return True

    def _on_training_end(self) -> None:
        if int(self.num_timesteps) > self._last_eval_step:
            self._run_eval()


def _make_vec_env(config: TrainConfig, normalizer: ObservationNormalizer) -> DummyVecEnv:
    n_envs = max(1, int(config.n_envs))

    def make_single(rank: int):
        def _init() -> Monitor:
            env = DoubleCartPoleEnv(config=config.env, normalizer=normalizer)
            env.reset(seed=config.seed + rank)
            return Monitor(env)

        return _init

    return DummyVecEnv([make_single(i) for i in range(n_envs)])


def train_sb3_algo(config: TrainConfig, run_dir: Path, algo_name: str) -> dict[str, Any]:
    """Train PPO or SAC with deterministic seeding, vectorization, and unified checkpointing."""
    set_global_seed(config.seed)
    params = dict(config.algo.params)

    total_timesteps = int(params.pop("total_timesteps", 50_000))
    eval_freq = int(params.pop("eval_freq", max(2000, total_timesteps // 10)))
    device = str(params.pop("device", "cpu"))
    net_arch = params.pop("net_arch", [64, 64])

    normalizer = ObservationNormalizer(mode=config.env.obs_norm_mode, obs_dim=6)
    vec_env = _make_vec_env(config, normalizer)
    episode_logger = EpisodeLogger(run_dir)
    callback = BenchmarkEvalCallback(
        train_config=config,
        normalizer=normalizer,
        run_dir=run_dir,
        episode_logger=episode_logger,
        eval_freq=eval_freq,
        algo_name=algo_name,
    )

    policy_kwargs = params.pop("policy_kwargs", {"net_arch": net_arch})

    if algo_name == "ppo":
        ppo_defaults: dict[str, Any] = {
            "learning_rate": 3e-4,
            "n_steps": 512,
            "batch_size": 128,
            "n_epochs": 10,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": 0.0,
        }
        ppo_defaults.update(params)
        model: PPO | SAC = PPO(
            "MlpPolicy",
            vec_env,
            seed=config.seed,
            device=device,
            policy_kwargs=policy_kwargs,
            verbose=0,
            **ppo_defaults,
        )
    elif algo_name == "sac":
        sac_defaults: dict[str, Any] = {
            "learning_rate": 3e-4,
            "buffer_size": 100_000,
            "learning_starts": 1000,
            "batch_size": 256,
            "tau": 0.005,
            "gamma": 0.99,
            "train_freq": 1,
            "gradient_steps": 1,
        }
        sac_defaults.update(params)
        model = SAC(
            "MlpPolicy",
            vec_env,
            seed=config.seed,
            device=device,
            policy_kwargs=policy_kwargs,
            verbose=0,
            **sac_defaults,
        )
    else:
        raise ValueError(f"Unsupported SB3 algorithm '{algo_name}'")

    try:
        model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=False)
    finally:
        vec_env.close()
        episode_logger.close()

    return {
        "algo": algo_name,
        "checkpoint_dir": str(run_dir / "best_model"),
        "best_metrics": callback.best_metrics,
        "total_env_steps": total_timesteps,
    }


def train_ppo(config: TrainConfig, run_dir: Path) -> dict[str, Any]:
    """Train a PPO agent."""
    return train_sb3_algo(config, run_dir, algo_name="ppo")


def train_sac(config: TrainConfig, run_dir: Path) -> dict[str, Any]:
    """Train a SAC agent."""
    return train_sb3_algo(config, run_dir, algo_name="sac")
