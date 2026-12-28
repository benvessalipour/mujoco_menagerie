"""Algorithm registry and training dispatcher."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from src.algos.base import BasePolicy, CheckpointBundle, LinearPolicy, MLPPolicy, load_checkpoint, save_checkpoint
from src.algos.evolution import train_cem, train_cmaes
from src.algos.lqr import train_lqr
from src.algos.sb3_algos import train_ppo, train_sac
from src.config import TrainConfig

TrainerFn = Callable[[TrainConfig, Path], dict[str, Any]]

ALGO_TRAINERS: dict[str, TrainerFn] = {
    "lqr": train_lqr,
    "cem": train_cem,
    "cmaes": train_cmaes,
    "ppo": train_ppo,
    "sac": train_sac,
}


def train_algorithm(config: TrainConfig, run_dir: Path) -> dict[str, Any]:
    """Dispatch training to the configured algorithm."""
    key = config.algo.name.lower().strip()
    if key not in ALGO_TRAINERS:
        raise ValueError(f"Unknown algorithm '{config.algo.name}'. Available: {sorted(ALGO_TRAINERS)}")
    return ALGO_TRAINERS[key](config, run_dir)


__all__ = [
    "ALGO_TRAINERS",
    "BasePolicy",
    "CheckpointBundle",
    "LinearPolicy",
    "MLPPolicy",
    "load_checkpoint",
    "save_checkpoint",
    "train_algorithm",
]
