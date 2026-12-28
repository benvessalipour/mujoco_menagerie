"""Deterministic FIFO lag buffers and observation noise injection."""

from __future__ import annotations

from collections import deque

import numpy as np


class FIFOLagBuffer:
    """Fixed-delay FIFO buffer supporting scalar or vector values.

    With ``delay_steps == 0``, ``push_and_pop(x)`` returns a copy of ``x`` immediately.
    With ``delay_steps == k > 0``, the buffer holds ``k`` elements initialized at
    ``reset()``. Each call to ``push_and_pop(x)`` pops the oldest element and pushes
    ``x``, introducing an exact ``k``-step pure transport delay.
    """

    def __init__(self, delay_steps: int, shape: tuple[int, ...] = (), dtype: np.dtype = np.float64):
        if delay_steps < 0:
            raise ValueError(f"delay_steps must be >= 0, got {delay_steps}")
        self.delay_steps = int(delay_steps)
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self._buffer: deque[np.ndarray] = deque()
        self.reset()

    def reset(self, fill_value: np.ndarray | float | None = None) -> None:
        """Reset and pre-fill the delay buffer."""
        self._buffer.clear()
        if self.delay_steps == 0:
            return
        if fill_value is None:
            template = np.zeros(self.shape, dtype=self.dtype)
        else:
            template = np.asarray(fill_value, dtype=self.dtype).reshape(self.shape)
        for _ in range(self.delay_steps):
            self._buffer.append(template.copy())

    def push_and_pop(self, value: np.ndarray | float) -> np.ndarray:
        """Push the newest value and return the value delayed by ``delay_steps``."""
        arr = np.asarray(value, dtype=self.dtype).reshape(self.shape).copy()
        if self.delay_steps == 0:
            return arr
        delayed = self._buffer.popleft()
        self._buffer.append(arr)
        return delayed.copy()

    def __len__(self) -> int:
        return len(self._buffer)


def apply_obs_noise(
    obs: np.ndarray,
    noise_std: float | list[float] | np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add deterministic zero-mean Gaussian noise to an observation vector."""
    std_arr = np.asarray(noise_std, dtype=np.float64)
    if std_arr.ndim == 0:
        if float(std_arr) <= 0.0:
            return obs.copy()
        std_vec = np.full(obs.shape, float(std_arr), dtype=np.float64)
    else:
        std_vec = std_arr.reshape(obs.shape)
        if np.all(std_vec <= 0.0):
            return obs.copy()
    noise = rng.normal(loc=0.0, scale=std_vec)
    return (obs + noise).astype(obs.dtype, copy=False)
