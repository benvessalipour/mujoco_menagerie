"""Unit tests for DoubleCartPoleEnv shapes, determinism, dt, normalization, and termination."""

from __future__ import annotations

import unittest

import numpy as np

from src.config import EnvConfig
from src.env import DoubleCartPoleEnv, make_env
from src.normalization import ObservationNormalizer


class TestDoubleCartPoleEnv(unittest.TestCase):
    def test_shapes_and_dt(self) -> None:
        cfg = EnvConfig(timestep=0.002, frame_skip=10, max_steps=100, normalize_action=True)
        env = make_env(cfg, seed=123)
        obs, info = env.reset(seed=123)

        self.assertEqual(obs.shape, (6,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertAlmostEqual(env.dt, 0.02, places=8)
        self.assertEqual(env.action_space.shape, (1,))
        self.assertEqual(float(env.action_space.low[0]), -1.0)
        self.assertEqual(float(env.action_space.high[0]), 1.0)
        self.assertIn("true_state", info)
        env.close()

    def test_reset_and_step_determinism(self) -> None:
        cfg = EnvConfig(max_steps=50, obs_noise_std=0.01)
        env1 = DoubleCartPoleEnv(config=cfg)
        env2 = DoubleCartPoleEnv(config=cfg)

        obs1, _ = env1.reset(seed=42)
        obs2, _ = env2.reset(seed=42)
        np.testing.assert_allclose(obs1, obs2, atol=1e-7)

        rng_act = np.random.default_rng(7)
        for _ in range(15):
            a = np.array([rng_act.uniform(-1.0, 1.0)], dtype=np.float32)
            o1, r1, term1, trunc1, _ = env1.step(a)
            o2, r2, term2, trunc2, _ = env2.step(a)
            np.testing.assert_allclose(o1, o2, atol=1e-7)
            self.assertAlmostEqual(r1, r2, places=10)
            self.assertEqual(term1, term2)
            self.assertEqual(trunc1, trunc2)

        obs3, _ = env1.reset(seed=99)
        self.assertFalse(np.allclose(obs1, obs3))
        env1.close()
        env2.close()

    def test_termination_and_truncation(self) -> None:
        cfg = EnvConfig(max_steps=5)
        env = DoubleCartPoleEnv(config=cfg)
        env.reset(seed=0, options={"state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]})
        for i in range(5):
            _, _, term, trunc, _ = env.step(np.array([0.0], dtype=np.float32))
            if i < 4:
                self.assertFalse(term)
                self.assertFalse(trunc)
            else:
                self.assertFalse(term)
                self.assertTrue(trunc)

        # Force boundary violation on angle
        env.reset(seed=0, options={"state": [0.0, 0.0, 0.75, 0.0, 0.0, 0.0]})
        _, _, term, trunc, _ = env.step(np.array([0.0], dtype=np.float32))
        self.assertTrue(term)
        self.assertFalse(trunc)
        env.close()

    def test_normalizer_modes_and_serialization(self) -> None:
        norm = ObservationNormalizer(mode="running", obs_dim=6)
        samples = np.array(
            [
                [0.1, 0.2, 0.05, -0.1, 0.02, 0.3],
                [-0.1, -0.2, -0.05, 0.1, -0.02, -0.3],
                [0.3, 0.4, 0.15, -0.3, 0.06, 0.6],
            ],
            dtype=np.float64,
        )
        for row in samples:
            norm.normalize(row, update=True)

        restored = ObservationNormalizer.from_dict(norm.to_dict())
        test_x = np.array([0.05, -0.1, 0.02, 0.2, -0.01, 0.1], dtype=np.float64)
        np.testing.assert_allclose(norm.normalize(test_x, update=False), restored.normalize(test_x, update=False))
        np.testing.assert_allclose(restored.denormalize(restored.normalize(test_x, update=False)), test_x, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
