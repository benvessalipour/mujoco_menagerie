"""Unit tests for FIFO lag buffers, ms-to-step conversion, and env action/obs latency."""

from __future__ import annotations

import unittest

import numpy as np

from src.buffers import FIFOLagBuffer
from src.config import EnvConfig, resolve_lag_steps
from src.env import DoubleCartPoleEnv


class TestLagBuffers(unittest.TestCase):
    def test_fifo_buffer_zero_and_nonzero_delay(self) -> None:
        buf0 = FIFOLagBuffer(delay_steps=0, shape=())
        self.assertEqual(float(buf0.push_and_pop(3.5)), 3.5)

        buf2 = FIFOLagBuffer(delay_steps=2, shape=())
        buf2.reset(0.0)
        outputs = [float(buf2.push_and_pop(v)) for v in [10.0, 20.0, 30.0, 40.0]]
        self.assertEqual(outputs, [0.0, 0.0, 10.0, 20.0])

        vbuf = FIFOLagBuffer(delay_steps=2, shape=(2,))
        vbuf.reset(np.array([1.0, 2.0]))
        np.testing.assert_allclose(vbuf.push_and_pop(np.array([3.0, 4.0])), [1.0, 2.0])
        np.testing.assert_allclose(vbuf.push_and_pop(np.array([5.0, 6.0])), [1.0, 2.0])
        np.testing.assert_allclose(vbuf.push_and_pop(np.array([7.0, 8.0])), [3.0, 4.0])

    def test_ms_to_steps_resolution(self) -> None:
        self.assertEqual(resolve_lag_steps(lag_steps=0, lag_ms=40.0, dt_s=0.02), 2)
        self.assertEqual(resolve_lag_steps(lag_steps=3, lag_ms=None, dt_s=0.02), 3)
        with self.assertRaises(ValueError):
            resolve_lag_steps(lag_steps=-1, lag_ms=None, dt_s=0.02)

    def test_env_action_lag_exact_steps(self) -> None:
        cfg = EnvConfig(action_lag_steps=2, obs_norm_mode="none", normalize_action=True, action_limit=200.0)
        env = DoubleCartPoleEnv(config=cfg)
        env.reset(seed=0, options={"state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]})

        _, _, _, _, info1 = env.step(np.array([1.0], dtype=np.float32))
        _, _, _, _, info2 = env.step(np.array([-0.5], dtype=np.float32))
        _, _, _, _, info3 = env.step(np.array([0.0], dtype=np.float32))
        _, _, _, _, info4 = env.step(np.array([0.0], dtype=np.float32))

        self.assertAlmostEqual(info1["applied_action"], 0.0, places=6)
        self.assertAlmostEqual(info2["applied_action"], 0.0, places=6)
        self.assertAlmostEqual(info3["applied_action"], 200.0, places=6)
        self.assertAlmostEqual(info4["applied_action"], -100.0, places=6)
        env.close()

    def test_env_obs_lag_and_noise_determinism(self) -> None:
        cfg = EnvConfig(obs_lag_steps=2, obs_norm_mode="none", obs_noise_std=0.0)
        env = DoubleCartPoleEnv(config=cfg)
        obs0, _ = env.reset(seed=1, options={"state": [0.01, 0.0, 0.05, 0.0, -0.04, 0.0]})

        obs1, _, _, _, info1 = env.step(np.array([0.5], dtype=np.float32))
        obs2, _, _, _, info2 = env.step(np.array([0.5], dtype=np.float32))
        obs3, _, _, _, _ = env.step(np.array([0.5], dtype=np.float32))

        np.testing.assert_allclose(obs1, obs0, atol=1e-6)
        np.testing.assert_allclose(obs2, obs0, atol=1e-6)
        np.testing.assert_allclose(obs3, info1["true_state"], atol=1e-6)
        self.assertFalse(np.allclose(info2["true_state"], obs0))
        env.close()


if __name__ == "__main__":
    unittest.main()
