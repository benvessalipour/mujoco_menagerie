"""Visualize a trained Unitree G1 standing policy in MuJoCo."""

from pathlib import Path
import time
import mujoco
import mujoco.viewer
from stable_baselines3 import PPO

import config
from env import G1StandEnv


def apply_render_flags(viewer: mujoco.viewer.Handle) -> None:
    """Disable expensive visual effects configured in config.py."""
    with viewer.lock():
        for flag, value in config.VIEWER_RENDER_FLAGS.items():
            viewer.user_scn.flags[flag] = value


def watch(policy_path: Path = config.POLICY_PATH) -> None:
    """Load the saved policy and run the passive MuJoCo viewer."""
    zip_path = policy_path.with_suffix(".zip")
    if not zip_path.exists():
        raise FileNotFoundError(
            f"Policy not found at {zip_path}. Run z_unitree_rl/train.py first."
        )

    env = G1StandEnv()
    policy = PPO.load(str(policy_path), env=env)
    obs, _ = env.reset()

    try:
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            apply_render_flags(viewer)
            while viewer.is_running():
                t0 = time.time()
                action, _ = policy.predict(obs, deterministic=True)
                obs, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    obs, _ = env.reset()
                viewer.sync()
                dt = env.model.opt.timestep - (time.time() - t0)
                if dt > 0:
                    time.sleep(dt)
    finally:
        env.close()


if __name__ == "__main__":
    watch()
