# 1D Double Cart-Pole MuJoCo RL & Control Benchmark

A modular, reproducible benchmark pipeline for evaluating classical optimal control, evolutionary strategies, and deep reinforcement learning on a 1D Double Cart-Pole (`slider`, `hinge1`, `hinge2`) in MuJoCo, with systematic modeling of actuation/observation latency and sensor noise.

## Directory Layout

```text
pendulum/
├── configs/
│   ├── default.yaml            # Single-run default config
│   └── ablation_suite.yaml     # Multi-seed ablation suite config
├── src/
│   ├── config.py               # Dataclasses & YAML/JSON config I/O
│   ├── buffers.py              # Deterministic FIFO delay buffers & Gaussian obs noise
│   ├── rewards.py              # Dense shaped, sparse/energy, and LQR quadratic rewards
│   ├── normalization.py        # Observation normalization & action scaling
│   ├── env.py                  # Gymnasium DoubleCartPoleEnv (MuJoCo)
│   ├── logging_utils.py        # Deterministic seeding, CSV/JSONL logging, episode evaluator
│   ├── plotting.py             # Learning curves & lag-degradation plots
│   └── algos/
│       ├── base.py             # BasePolicy, LinearPolicy, MLPPolicy, unified checkpoint I/O
│       ├── lqr.py              # Finite-difference MuJoCo linearization & DARE LQR solver
│       ├── evolution.py        # CEM & pure-NumPy CMA-ES (with LQR/PD/zero initialization)
│       └── sb3_algos.py        # Vectorized & seeded Stable-Baselines3 PPO & SAC
├── tests/                      # Unit & integration tests (unittest / pytest compatible)
├── train.py                    # Single-run CLI / YAML trainer
├── experiments.py              # Automated multi-seed ablation runner (lag x reward x algo)
├── eval.py                     # Held-out state & lag sweep evaluator + summary tables + plots
└── run_viewer.py               # Decoupled interactive MuJoCo viewer for any saved checkpoint
```

## Quick Start

Use the repository virtual environment (`../.venv/bin/python`, or `../.venv/bin/mjpython` for the macOS interactive viewer):

### 1. Train a Single Run

```bash
# LQR baseline
../.venv/bin/python train.py --algo lqr --reward dense --action-lag-steps 0 --seed 0

# CMA-ES initialized from LQR under 2-step (40 ms) control lag
../.venv/bin/python train.py --algo cmaes --reward dense --action-lag-steps 2 --generations 25 --seed 0

# Vectorized PPO or SAC
../.venv/bin/python train.py --algo ppo --reward dense --action-lag-steps 1 --total-timesteps 50000 --seed 0
../.venv/bin/python train.py --algo sac --reward lqr --action-lag-ms 40 --total-timesteps 30000 --seed 0
```

### 2. Run Automated Ablations

```bash
# Quick smoke ablation across lags, rewards, and algorithms
../.venv/bin/python experiments.py --quick --lags 0 1 2 5 10 --rewards dense sparse_energy lqr --seeds 0 1

# Full YAML-configured ablation suite
../.venv/bin/python experiments.py --config configs/ablation_suite.yaml
```

### 3. Evaluate Across Held-Out States & Lag Sweeps

```bash
../.venv/bin/python eval.py --experiment-dir experiments/ablation --lags 0 1 2 5 10 --n-episodes 20 --output-dir eval_results
```

Outputs `eval_detailed.csv`, `eval_summary.csv`, `lag_degradation.png`, and `learning_curves.png`.

### 4. Visual Inspection

```bash
../.venv/bin/mjpython run_viewer.py --checkpoint runs/default/cmaes_dense_lag2_seed0/best_model
```

### 5. Run Tests

```bash
../.venv/bin/python -m unittest discover -s tests -v
# or with pytest if installed:
pytest -v
```
