"""Observation normalization and action scaling shared across all controllers."""

from __future__ import annotations

from typing import Any

import numpy as np

# Physical characteristic scales for [x, dx, th1, dth1, th2, dth2]
DEFAULT_PHYSICAL_OBS_SCALE = np.array([1.8, 5.0, 0.7, 10.0, 0.7, 10.0], dtype=np.float64)


class ObservationNormalizer:
    """Unified observation normalizer supporting 'physical', 'running', and 'none' modes."""

    def __init__(
        self,
        mode: str = "physical",
        obs_dim: int = 6,
        physical_scale: np.ndarray | None = None,
        clip_range: float = 10.0,
        eps: float = 1e-8,
    ):
        mode = mode.lower().strip()
        if mode not in {"physical", "running", "none"}:
            raise ValueError(f"Unsupported obs_norm_mode '{mode}'. Expected 'physical', 'running', or 'none'.")
        self.mode = mode
        self.obs_dim = int(obs_dim)
        self.clip_range = float(clip_range)
        self.eps = float(eps)
        self.physical_scale = (
            DEFAULT_PHYSICAL_OBS_SCALE.copy()
            if physical_scale is None
            else np.asarray(physical_scale, dtype=np.float64).reshape(self.obs_dim)
        )

        # Welford online statistics for 'running' mode
        self.count: float = 0.0
        self.mean = np.zeros(self.obs_dim, dtype=np.float64)
        self.m2 = np.ones(self.obs_dim, dtype=np.float64)
        self.training: bool = True

    def update(self, obs: np.ndarray) -> None:
        """Update running mean/variance statistics from a single obs or batch of obs."""
        if self.mode != "running" or not self.training:
            return
        x = np.asarray(obs, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        for row in x:
            self.count += 1.0
            delta = row - self.mean
            self.mean += delta / self.count
            delta2 = row - self.mean
            self.m2 += delta * delta2

    @property
    def std(self) -> np.ndarray:
        """Current standard deviation used for normalization."""
        if self.mode == "physical":
            return self.physical_scale
        if self.mode == "none":
            return np.ones(self.obs_dim, dtype=np.float64)
        if self.count < 2.0:
            return np.ones(self.obs_dim, dtype=np.float64)
        var = np.maximum(self.m2 / (self.count - 1.0), self.eps)
        return np.sqrt(var)

    @property
    def offset(self) -> np.ndarray:
        """Current mean offset subtracted before scaling."""
        if self.mode == "running":
            return self.mean
        return np.zeros(self.obs_dim, dtype=np.float64)

    def normalize(self, obs: np.ndarray, update: bool = False) -> np.ndarray:
        """Normalize an observation vector (or batch) into controller coordinates."""
        arr = np.asarray(obs, dtype=np.float64)
        if update:
            self.update(arr)
        if self.mode == "none":
            return arr.copy()
        normed = (arr - self.offset) / np.maximum(self.std, self.eps)
        return np.clip(normed, -self.clip_range, self.clip_range)

    def denormalize(self, normed_obs: np.ndarray) -> np.ndarray:
        """Map normalized observation back to physical state units."""
        arr = np.asarray(normed_obs, dtype=np.float64)
        if self.mode == "none":
            return arr.copy()
        return arr * self.std + self.offset

    def set_training(self, training: bool) -> None:
        """Freeze or unfreeze running statistics."""
        self.training = bool(training)

    def to_dict(self) -> dict[str, Any]:
        """Serialize normalizer state for checkpoint persistence."""
        return {
            "mode": self.mode,
            "obs_dim": self.obs_dim,
            "clip_range": self.clip_range,
            "eps": self.eps,
            "physical_scale": self.physical_scale.tolist(),
            "count": self.count,
            "mean": self.mean.tolist(),
            "m2": self.m2.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ObservationNormalizer":
        """Restore normalizer state from a checkpoint dictionary."""
        obj = cls(
            mode=data["mode"],
            obs_dim=int(data["obs_dim"]),
            physical_scale=np.asarray(data["physical_scale"], dtype=np.float64),
            clip_range=float(data.get("clip_range", 10.0)),
            eps=float(data.get("eps", 1e-8)),
        )
        obj.count = float(data.get("count", 0.0))
        obj.mean = np.asarray(data.get("mean", np.zeros(obj.obs_dim)), dtype=np.float64)
        obj.m2 = np.asarray(data.get("m2", np.ones(obj.obs_dim)), dtype=np.float64)
        obj.training = False
        return obj


def scale_action(action: float | np.ndarray, action_limit: float, normalized: bool) -> float:
    """Clip and convert policy action into physical force in [-action_limit, action_limit]."""
    val = float(np.asarray(action, dtype=np.float64).reshape(-1)[0])
    if normalized:
        clipped = float(np.clip(val, -1.0, 1.0))
        return clipped * float(action_limit)
    return float(np.clip(val, -action_limit, action_limit))


def unscale_action(physical_action: float, action_limit: float, normalized: bool) -> float:
    """Convert physical force into policy action coordinates."""
    clipped = float(np.clip(physical_action, -action_limit, action_limit))
    if normalized:
        return clipped / float(action_limit)
    return clipped
