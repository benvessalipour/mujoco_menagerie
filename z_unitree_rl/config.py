"""Centralized configuration for Unitree G1 standing RL."""

from pathlib import Path
import mujoco

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_XML_PATH = Path("unitree_g1/scene_mjx.xml")
POLICY_SAVE_PATH = Path("z_unitree_rl/models/ppo_g1_stand")

# Resolve relative to mujoco_menagerie root so scripts work from any cwd.
XML_PATH = ROOT_DIR / MODEL_XML_PATH
POLICY_PATH = ROOT_DIR / POLICY_SAVE_PATH

# PD controller parameters.
KP = 75.0
KD = 3.0
ACTION_SCALE = 0.25

# Episode & termination parameters.
MAX_STEPS = 1000
MIN_HEIGHT = 0.45
MAX_HEIGHT = 1.2
MIN_UPRIGHT_Z = 0.5

# Standing reward weights & scales.
UPRIGHT_WEIGHT = 0.5
HEIGHT_WEIGHT = 0.5
TILT_SCALE = 4.0
HEIGHT_SCALE = 10.0
VEL_PENALTY_WEIGHT = 1e-4
ACTION_PENALTY_WEIGHT = 5e-4
ACTION_RATE_PENALTY_WEIGHT = 1e-3

# PPO training hyperparameters.
TOTAL_TIMESTEPS = 500_000
PPO_POLICY = "MlpPolicy"
PPO_HYPERPARAMS = {
    "n_steps": 2048,
    "batch_size": 64,
    "learning_rate": 3e-4,
}

# Evaluation parameters.
EVAL_EPISODES = 5

# MuJoCo viewer render flags (shadows, reflections, haze disabled).
VIEWER_RENDER_FLAGS = {
    mujoco.mjtRndFlag.mjRND_SHADOW: 0,
    mujoco.mjtRndFlag.mjRND_REFLECTION: 0,
    mujoco.mjtRndFlag.mjRND_HAZE: 0,
}

TERMINATE_AFTER_FALL = False