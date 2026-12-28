"""Base policy, trainer, and unified checkpoint persistence abstractions."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.config import AlgoConfig, EnvConfig, TrainConfig, _merge_dataclass
from src.normalization import ObservationNormalizer

CHECKPOINT_FORMAT_VERSION = "1.0"


class BasePolicy(ABC):
    """Unified policy interface shared across LQR, CEM, CMA-ES, PPO, and SAC."""

    algo_name: str = "base"

    def reset(self) -> None:
        """Reset any internal policy state between episodes."""

    @abstractmethod
    def predict(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Return an action array of shape (1,) in the environment's action space."""

    @abstractmethod
    def save_weights(self, directory: Path) -> str:
        """Persist algorithm-specific weights into ``directory`` and return the relative filename."""


class LinearPolicy(BasePolicy):
    """Linear feedback policy u = clip(w @ obs + b, -bound, bound)."""

    def __init__(
        self,
        weights: np.ndarray,
        bias: float = 0.0,
        action_bound: float = 1.0,
        algo_name: str = "linear",
    ):
        self.weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        self.bias = float(bias)
        self.action_bound = float(action_bound)
        self.algo_name = algo_name

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        obs_arr = np.asarray(obs, dtype=np.float64).reshape(-1)
        val = float(self.weights @ obs_arr + self.bias)
        clipped = float(np.clip(val, -self.action_bound, self.action_bound))
        return np.array([clipped], dtype=np.float32)

    def save_weights(self, directory: Path) -> str:
        filename = "linear_weights.npz"
        np.savez(
            directory / filename,
            weights=self.weights,
            bias=np.array([self.bias], dtype=np.float64),
            action_bound=np.array([self.action_bound], dtype=np.float64),
        )
        return filename

    @classmethod
    def from_weights_file(cls, path: Path, algo_name: str = "linear") -> "LinearPolicy":
        data = np.load(path)
        return cls(
            weights=data["weights"],
            bias=float(data["bias"][0]),
            action_bound=float(data["action_bound"][0]),
            algo_name=algo_name,
        )


class TorchMLP(nn.Module):
    """Simple tanh-activated MLP for evolutionary nonlinear policies."""

    def __init__(self, obs_dim: int = 6, hidden_sizes: tuple[int, ...] = (32, 32), act_dim: int = 1):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.Tanh())
            in_dim = h
        layers.append(nn.Linear(in_dim, act_dim))
        layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPPolicy(BasePolicy):
    """Nonlinear PyTorch MLP policy parameterized by a flat weight vector."""

    def __init__(
        self,
        obs_dim: int = 6,
        hidden_sizes: tuple[int, ...] = (32, 32),
        action_bound: float = 1.0,
        algo_name: str = "mlp",
    ):
        self.obs_dim = int(obs_dim)
        self.hidden_sizes = tuple(int(h) for h in hidden_sizes)
        self.action_bound = float(action_bound)
        self.algo_name = algo_name
        self.model = TorchMLP(self.obs_dim, self.hidden_sizes, act_dim=1)
        self.model.eval()

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def get_flat_params(self) -> np.ndarray:
        with torch.no_grad():
            return np.concatenate([p.detach().cpu().numpy().reshape(-1) for p in self.model.parameters()])

    def set_flat_params(self, flat: np.ndarray) -> None:
        arr = np.asarray(flat, dtype=np.float32).reshape(-1)
        offset = 0
        with torch.no_grad():
            for p in self.model.parameters():
                n = p.numel()
                p.copy_(torch.from_numpy(arr[offset : offset + n].reshape(p.shape)))
                offset += n

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        obs_t = torch.as_tensor(np.asarray(obs, dtype=np.float32).reshape(1, -1))
        with torch.no_grad():
            out = self.model(obs_t).squeeze(0).cpu().numpy() * self.action_bound
        clipped = np.clip(out, -self.action_bound, self.action_bound).astype(np.float32)
        return clipped.reshape(1)

    def save_weights(self, directory: Path) -> str:
        filename = "mlp_weights.pt"
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "obs_dim": self.obs_dim,
                "hidden_sizes": self.hidden_sizes,
                "action_bound": self.action_bound,
            },
            directory / filename,
        )
        return filename

    @classmethod
    def from_weights_file(cls, path: Path, algo_name: str = "mlp") -> "MLPPolicy":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        policy = cls(
            obs_dim=int(payload["obs_dim"]),
            hidden_sizes=tuple(payload["hidden_sizes"]),
            action_bound=float(payload["action_bound"]),
            algo_name=algo_name,
        )
        policy.model.load_state_dict(payload["state_dict"])
        policy.model.eval()
        return policy


@dataclass
class CheckpointBundle:
    """Loaded checkpoint containing policy, configs, normalizer, and summary metrics."""

    policy: BasePolicy
    env_config: EnvConfig
    algo_config: AlgoConfig
    normalizer: ObservationNormalizer
    metrics: dict[str, Any]
    checkpoint_dir: Path


def save_checkpoint(
    directory: str | Path,
    policy: BasePolicy,
    train_config: TrainConfig,
    normalizer: ObservationNormalizer,
    metrics: dict[str, Any] | None = None,
) -> Path:
    """Save a complete, self-contained policy checkpoint."""
    ckpt_dir = Path(directory)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    weights_file = policy.save_weights(ckpt_dir)

    manifest = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "algo_name": policy.algo_name,
        "weights_file": weights_file,
        "policy_class": type(policy).__name__,
        "seed": train_config.seed,
        "env_config": asdict(train_config.env),
        "algo_config": asdict(train_config.algo),
        "normalizer": normalizer.to_dict(),
        "metrics": metrics or {},
    }
    (ckpt_dir / "checkpoint.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return ckpt_dir


def load_checkpoint(path: str | Path) -> CheckpointBundle:
    """Load a checkpoint directory (or legacy .npy weights file)."""
    p = Path(path)
    if p.is_file() and p.suffix == ".npy":
        # Legacy policy_weights.npy compatibility (physical units, unnormalized)
        weights = np.load(p)
        env_cfg = EnvConfig(obs_norm_mode="none", normalize_action=False)
        algo_cfg = AlgoConfig(name="legacy_linear")
        norm = ObservationNormalizer(mode="none", obs_dim=6)
        policy = LinearPolicy(weights=weights, action_bound=env_cfg.action_limit, algo_name="legacy_linear")
        return CheckpointBundle(
            policy=policy,
            env_config=env_cfg,
            algo_config=algo_cfg,
            normalizer=norm,
            metrics={},
            checkpoint_dir=p.parent,
        )

    ckpt_dir = p.parent if p.is_file() and p.name == "checkpoint.json" else p
    manifest_path = ckpt_dir / "checkpoint.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Checkpoint manifest not found at {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    env_cfg = _merge_dataclass(EnvConfig, manifest["env_config"])
    algo_cfg = _merge_dataclass(AlgoConfig, manifest["algo_config"])
    norm = ObservationNormalizer.from_dict(manifest["normalizer"])
    weights_path = ckpt_dir / manifest["weights_file"]
    policy_cls = manifest["policy_class"]
    algo_name = manifest["algo_name"]

    if policy_cls == "LinearPolicy":
        policy: BasePolicy = LinearPolicy.from_weights_file(weights_path, algo_name=algo_name)
    elif policy_cls == "MLPPolicy":
        policy = MLPPolicy.from_weights_file(weights_path, algo_name=algo_name)
    elif policy_cls == "SB3PolicyAdapter":
        from src.algos.sb3_algos import SB3PolicyAdapter

        policy = SB3PolicyAdapter.from_weights_file(weights_path, algo_name=algo_name)
    else:
        raise ValueError(f"Unknown policy_class '{policy_cls}' in {manifest_path}")

    return CheckpointBundle(
        policy=policy,
        env_config=env_cfg,
        algo_config=algo_cfg,
        normalizer=norm,
        metrics=manifest.get("metrics", {}),
        checkpoint_dir=ckpt_dir,
    )
