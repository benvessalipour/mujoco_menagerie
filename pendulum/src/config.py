"""Configuration dataclasses and YAML/JSON serialization helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EnvConfig:
    """Configuration for the 1D Double Cart-Pole MuJoCo environment."""

    timestep: float = 0.002
    frame_skip: int = 10
    max_steps: int = 500
    action_limit: float = 200.0

    # Latency & sensor noise modeling
    action_lag_steps: int = 0
    action_lag_ms: float | None = None
    obs_lag_steps: int = 0
    obs_lag_ms: float | None = None
    obs_noise_std: float | list[float] = 0.0

    # Reward / cost specification
    reward_type: str = "dense"
    reward_params: dict[str, Any] = field(default_factory=dict)

    # Consistent normalization & scaling across algorithms
    obs_norm_mode: str = "physical"  # "physical", "running", "none"
    normalize_action: bool = True

    # Initial state distribution & termination bounds
    init_x_range: float = 0.05
    init_th1_range: float = 0.08
    init_th2_range: float = 0.08
    init_vel_range: float = 0.0
    x_threshold: float = 1.8
    th1_threshold: float = 0.7
    th2_threshold: float = 0.7

    @property
    def dt(self) -> float:
        """Control step duration in seconds."""
        return float(self.timestep) * int(self.frame_skip)

    @property
    def resolved_action_lag_steps(self) -> int:
        """Resolve action lag in discrete control steps."""
        return resolve_lag_steps(self.action_lag_steps, self.action_lag_ms, self.dt)

    @property
    def resolved_obs_lag_steps(self) -> int:
        """Resolve observation lag in discrete control steps."""
        return resolve_lag_steps(self.obs_lag_steps, self.obs_lag_ms, self.dt)


@dataclass
class AlgoConfig:
    """Algorithm selection and hyperparameters."""

    name: str = "lqr"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainConfig:
    """Single training run configuration."""

    seed: int = 0
    output_dir: str = "runs/default"
    run_name: str = ""
    n_envs: int = 4
    eval_episodes: int = 10
    eval_seed_offset: int = 10000
    env: EnvConfig = field(default_factory=EnvConfig)
    algo: AlgoConfig = field(default_factory=AlgoConfig)


@dataclass
class EvalConfig:
    """Evaluation suite configuration."""

    checkpoints: list[str] = field(default_factory=list)
    output_dir: str = "eval_results"
    n_episodes: int = 20
    eval_seed_offset: int = 50000
    lag_sweep_steps: list[int] = field(default_factory=lambda: [0, 1, 2, 5, 10])
    heldout_init_vel_range: float = 0.15
    heldout_angle_scale: float = 1.25


@dataclass
class ExperimentConfig:
    """Automated multi-seed ablation experiment suite configuration."""

    output_dir: str = "experiments/ablation"
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    lag_steps: list[int] = field(default_factory=lambda: [0, 1, 2, 5, 10])
    reward_types: list[str] = field(default_factory=lambda: ["dense", "sparse_energy", "lqr"])
    algos: list[AlgoConfig] = field(default_factory=list)
    base_env: EnvConfig = field(default_factory=EnvConfig)
    n_envs: int = 4
    eval_episodes: int = 10
    eval_seed_offset: int = 20000


def resolve_lag_steps(lag_steps: int, lag_ms: float | None, dt_s: float) -> int:
    """Convert step or millisecond lag configuration into non-negative control steps."""
    if lag_ms is not None:
        if lag_ms < 0:
            raise ValueError(f"lag_ms must be >= 0, got {lag_ms}")
        if dt_s <= 0:
            raise ValueError(f"dt_s must be > 0, got {dt_s}")
        return int(round(lag_ms / (dt_s * 1000.0)))
    if lag_steps < 0:
        raise ValueError(f"lag_steps must be >= 0, got {lag_steps}")
    return int(lag_steps)


def _merge_dataclass(cls: type, data: dict[str, Any] | None) -> Any:
    """Recursively instantiate a dataclass from a partial dict."""
    if data is None:
        return cls()
    if isinstance(data, cls):
        return data
    kwargs: dict[str, Any] = {}
    for field_name, field_obj in cls.__dataclass_fields__.items():
        if field_name not in data:
            continue
        val = data[field_name]
        if field_name == "env" or field_name == "base_env":
            kwargs[field_name] = _merge_dataclass(EnvConfig, val)
        elif field_name == "algo":
            kwargs[field_name] = _merge_dataclass(AlgoConfig, val)
        elif field_name == "algos":
            kwargs[field_name] = [_merge_dataclass(AlgoConfig, item) for item in val]
        else:
            kwargs[field_name] = val
    return cls(**kwargs)


def load_yaml_or_json(path: str | Path) -> dict[str, Any]:
    """Load a YAML or JSON configuration dictionary from disk."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        return json.loads(text)
    loaded = yaml.safe_load(text)
    return loaded if loaded is not None else {}


def load_train_config(path: str | Path) -> TrainConfig:
    """Load a TrainConfig from a YAML or JSON file."""
    return _merge_dataclass(TrainConfig, load_yaml_or_json(path))


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML or JSON file."""
    return _merge_dataclass(ExperimentConfig, load_yaml_or_json(path))


def save_config(cfg: Any, path: str | Path) -> None:
    """Serialize any dataclass config to YAML or JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(cfg)
    if p.suffix.lower() == ".json":
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    else:
        p.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
