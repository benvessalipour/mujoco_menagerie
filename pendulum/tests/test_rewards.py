"""Unit tests for configurable reward/cost functions."""

from __future__ import annotations

import unittest

import numpy as np

from src.rewards import DenseShapedReward, LQRQuadraticReward, RewardContext, SparseEnergyReward, build_reward_fn


class TestRewards(unittest.TestCase):
    def test_dense_reward(self) -> None:
        fn = DenseShapedReward(w_x=0.5, w_dx=0.1, w_dth=0.05, w_u=1e-5, w_du=1e-6, termination_penalty=50.0)
        ctx = RewardContext(
            obs=np.zeros(6),
            next_obs=np.zeros(6),
            commanded_action=10.0,
            applied_action=10.0,
            prev_applied_action=0.0,
            terminated=False,
            truncated=False,
            step_idx=1,
            dt=0.02,
        )
        expected = 2.0 - 1e-5 * 100.0 - 1e-6 * 100.0
        self.assertAlmostEqual(fn(ctx), expected, places=9)

        ctx_term = RewardContext(**{**ctx.__dict__, "terminated": True})
        self.assertAlmostEqual(fn(ctx_term), expected - 50.0, places=9)

    def test_sparse_energy_reward(self) -> None:
        fn = SparseEnergyReward(alive_bonus=1.0, tol_x=0.5, tol_th=0.2, w_u=0.01, w_du=0.0, termination_penalty=10.0)
        in_zone = RewardContext(
            obs=np.zeros(6),
            next_obs=np.array([0.1, 0.0, 0.05, 0.0, -0.05, 0.0]),
            commanded_action=2.0,
            applied_action=2.0,
            prev_applied_action=2.0,
            terminated=False,
            truncated=False,
            step_idx=1,
            dt=0.02,
        )
        self.assertAlmostEqual(fn(in_zone), 1.0 - 0.01 * 4.0, places=9)

        out_zone = RewardContext(**{**in_zone.__dict__, "next_obs": np.array([0.8, 0.0, 0.0, 0.0, 0.0, 0.0])})
        self.assertAlmostEqual(fn(out_zone), -0.01 * 4.0, places=9)

    def test_lqr_quadratic_reward_and_registry(self) -> None:
        fn = build_reward_fn("lqr", q_diag=[1.0, 0.0, 2.0, 0.0, 2.0, 0.0], r_u=0.1, alive_offset=2.0)
        self.assertIsInstance(fn, LQRQuadraticReward)
        ctx = RewardContext(
            obs=np.zeros(6),
            next_obs=np.array([1.0, 0.0, 0.5, 0.0, 0.5, 0.0]),
            commanded_action=2.0,
            applied_action=2.0,
            prev_applied_action=2.0,
            terminated=False,
            truncated=False,
            step_idx=1,
            dt=0.02,
        )
        # cost = 1*1^2 + 2*0.25 + 2*0.25 + 0.1*4 = 1 + 0.5 + 0.5 + 0.4 = 2.4
        self.assertAlmostEqual(fn(ctx), 2.0 - 2.4, places=9)

        with self.assertRaises(ValueError):
            build_reward_fn("nonexistent_reward")


if __name__ == "__main__":
    unittest.main()
