"""Train a PPO policy for the Unitree G1 standing environment."""

from pathlib import Path
from stable_baselines3 import PPO

import config
from env import G1StandEnv


def train(
    total_timesteps: int = config.TOTAL_TIMESTEPS,
    policy_path: Path = config.POLICY_PATH,
) -> PPO:
    """Train PPO on G1StandEnv and save the resulting policy."""
    env = G1StandEnv()
    try:
        policy = PPO(
            config.PPO_POLICY,
            env,
            verbose=1,
            **config.PPO_HYPERPARAMS,
        )
        policy.learn(total_timesteps=total_timesteps)
        policy_path.parent.mkdir(parents=True, exist_ok=True)
        policy.save(str(policy_path))
        print(f"Saved trained policy to {policy_path}.zip")
        return policy
    finally:
        env.close()


if __name__ == "__main__":
    train()
