"""Configurable reward and cost functions for Double Cart-Pole control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class RewardContext:
    """Transition data passed to a reward/cost function."""

    obs: np.ndarray
    next_obs: np.ndarray
    commanded_action: float
    applied_action: float
    prev_applied_action: float
    terminated: bool
    truncated: bool
    step_idx: int
    dt: float


class RewardFn(Protocol):
    """Callable reward function interface."""

    def __call__(self, ctx: RewardContext) -> float: ...


class DenseShapedReward:
    """Dense upright + cart-centering + velocity damping + smoothness reward."""

    def __init__(
        self,
        w_x: float = 0.5,
        w_dx: float = 0.1,
        w_dth: float = 0.05,
        w_u: float = 1e-5,
        w_du: float = 1e-6,
        termination_penalty: float = 50.0,
    ):
        self.w_x = float(w_x)
        self.w_dx = float(w_dx)
        self.w_dth = float(w_dth)
        self.w_u = float(w_u)
        self.w_du = float(w_du)
        self.termination_penalty = float(termination_penalty)

    def __call__(self, ctx: RewardContext) -> float:
        x, dx, th1, dth1, th2, dth2 = ctx.next_obs
        u = float(ctx.applied_action)
        du = u - float(ctx.prev_applied_action)
        reward = (
            np.cos(th1)
            + np.cos(th2)
            - self.w_x * (x**2)
            - self.w_dx * (dx**2)
            - self.w_dth * (dth1**2 + dth2**2)
            - self.w_u * (u**2)
            - self.w_du * (du**2)
        )
        if ctx.terminated:
            reward -= self.termination_penalty
        return float(reward)


class SparseEnergyReward:
    """Sparse upright-zone survival bonus minus control energy and smoothness cost."""

    def __init__(
        self,
        alive_bonus: float = 1.0,
        tol_x: float = 0.5,
        tol_th: float = 0.2,
        w_u: float = 2e-5,
        w_du: float = 5e-6,
        termination_penalty: float = 20.0,
    ):
        self.alive_bonus = float(alive_bonus)
        self.tol_x = float(tol_x)
        self.tol_th = float(tol_th)
        self.w_u = float(w_u)
        self.w_du = float(w_du)
        self.termination_penalty = float(termination_penalty)

    def __call__(self, ctx: RewardContext) -> float:
        x, _, th1, _, th2, _ = ctx.next_obs
        u = float(ctx.applied_action)
        du = u - float(ctx.prev_applied_action)
        in_zone = (abs(x) <= self.tol_x) and (abs(th1) <= self.tol_th) and (abs(th2) <= self.tol_th)
        bonus = self.alive_bonus if (in_zone and not ctx.terminated) else 0.0
        reward = bonus - self.w_u * (u**2) - self.w_du * (du**2)
        if ctx.terminated:
            reward -= self.termination_penalty
        return float(reward)


class LQRQuadraticReward:
    """Negative LQR-style quadratic cost: -(s^T Q s + r_u * u^2)."""

    def __init__(
        self,
        q_diag: list[float] | tuple[float, ...] = (1.0, 0.1, 10.0, 0.5, 10.0, 0.5),
        r_u: float = 1e-4,
        alive_offset: float = 2.0,
        termination_penalty: float = 50.0,
    ):
        self.q_diag = np.asarray(q_diag, dtype=np.float64)
        if self.q_diag.shape != (6,):
            raise ValueError(f"q_diag must have length 6, got {self.q_diag.shape}")
        self.r_u = float(r_u)
        self.alive_offset = float(alive_offset)
        self.termination_penalty = float(termination_penalty)

    def __call__(self, ctx: RewardContext) -> float:
        s = np.asarray(ctx.next_obs, dtype=np.float64)
        u = float(ctx.applied_action)
        quad_cost = float(np.sum(self.q_diag * (s**2)) + self.r_u * (u**2))
        reward = self.alive_offset - quad_cost
        if ctx.terminated:
            reward -= self.termination_penalty
        return float(reward)


REWARD_REGISTRY: dict[str, type] = {
    "dense": DenseShapedReward,
    "sparse_energy": SparseEnergyReward,
    "lqr": LQRQuadraticReward,
}


def build_reward_fn(reward_type: str, **params: Any) -> RewardFn:
    """Instantiate a configured reward/cost function by name."""
    key = reward_type.lower().strip()
    if key not in REWARD_REGISTRY:
        raise ValueError(f"Unknown reward_type '{reward_type}'. Available: {sorted(REWARD_REGISTRY)}")
    return REWARD_REGISTRY[key](**params)
