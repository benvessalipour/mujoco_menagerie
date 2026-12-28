"""Tests for LQR, CEM, CMA-ES, PPO, SAC training and checkpoint save/load consistency."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.algos import MLPPolicy, load_checkpoint, save_checkpoint, train_algorithm
from src.config import AlgoConfig, EnvConfig, TrainConfig
from src.normalization import ObservationNormalizer


class TestAlgosAndCheckpoints(unittest.TestCase):
    def test_lqr_stabilizes_and_roundtrips_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = TrainConfig(
                seed=0,
                output_dir=tmp,
                eval_episodes=5,
                env=EnvConfig(max_steps=200, action_lag_steps=0, reward_type="dense"),
                algo=AlgoConfig(name="lqr"),
            )
            run_dir = Path(tmp) / "lqr_run"
            res = train_algorithm(cfg, run_dir)
            self.assertGreaterEqual(res["best_metrics"]["survival_rate"], 0.99)
            self.assertAlmostEqual(res["best_metrics"]["mean_survival_steps"], 200.0, places=5)

            bundle = load_checkpoint(res["checkpoint_dir"])
            sample_obs = np.array([0.02, -0.01, 0.04, 0.03, -0.03, 0.01], dtype=np.float32)
            a1 = bundle.policy.predict(sample_obs, deterministic=True)
            bundle2 = load_checkpoint(Path(res["checkpoint_dir"]) / "checkpoint.json")
            a2 = bundle2.policy.predict(sample_obs, deterministic=True)
            np.testing.assert_allclose(a1, a2, atol=1e-7)

    def test_mlp_checkpoint_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = TrainConfig(seed=3, env=EnvConfig(max_steps=50), algo=AlgoConfig(name="cmaes"))
            norm = ObservationNormalizer(mode="physical", obs_dim=6)
            mlp = MLPPolicy(obs_dim=6, hidden_sizes=(16, 16), action_bound=1.0, algo_name="cmaes")
            ckpt = save_checkpoint(Path(tmp) / "mlp_ckpt", mlp, cfg, norm, metrics={"mean_return": 1.0})
            loaded = load_checkpoint(ckpt)
            obs = np.array([0.1, -0.2, 0.05, 0.0, -0.05, 0.1], dtype=np.float32)
            np.testing.assert_allclose(mlp.predict(obs), loaded.policy.predict(obs), atol=1e-6)

    def test_cem_cmaes_ppo_sac_smoke_and_checkpoint_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            algo_specs = [
                ("cem", {"generations": 2, "pop_size": 6, "n_elite": 2, "n_rollouts": 1}),
                ("cmaes", {"generations": 2, "pop_size": 6, "n_rollouts": 1}),
                ("ppo", {"total_timesteps": 512, "n_steps": 64, "batch_size": 32, "eval_freq": 256}),
                ("sac", {"total_timesteps": 300, "learning_starts": 50, "batch_size": 32, "eval_freq": 150}),
            ]
            sample_obs = np.array([0.02, 0.01, -0.03, 0.02, 0.04, -0.01], dtype=np.float32)

            for name, params in algo_specs:
                cfg = TrainConfig(
                    seed=1,
                    output_dir=tmp,
                    n_envs=2,
                    eval_episodes=2,
                    env=EnvConfig(max_steps=40, action_lag_steps=1),
                    algo=AlgoConfig(name=name, params=params),
                )
                run_dir = Path(tmp) / f"{name}_run"
                res = train_algorithm(cfg, run_dir)
                ckpt_dir = Path(res["checkpoint_dir"])
                self.assertTrue((ckpt_dir / "checkpoint.json").exists())
                self.assertTrue((run_dir / "metrics.csv").exists())
                self.assertTrue((run_dir / "metrics.jsonl").exists())

                bundle = load_checkpoint(ckpt_dir)
                act = bundle.policy.predict(sample_obs, deterministic=True)
                self.assertEqual(act.shape, (1,))
                self.assertTrue(-1.0 <= float(act[0]) <= 1.0)


if __name__ == "__main__":
    unittest.main()
