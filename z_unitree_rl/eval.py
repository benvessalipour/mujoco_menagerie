"""Run headless evaluation on a trained Unitree G1 standing policy."""

from pathlib import Path
import numpy as np
from stable_baselines3 import PPO

import config
from env import G1StandEnv


def run_episode(env: G1StandEnv, policy: PPO) -> tuple[int, float]:
    """Run one deterministic episode and return (length, total_reward)."""
    obs, _ = env.reset()
    total_reward = 0.0
    steps = 0
    done = False

    while not done:
        action, _ = policy.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += float(reward)
        steps += 1
        done = terminated or truncated

    return steps, total_reward


def evaluate(
    policy_path: Path = config.POLICY_PATH,
    num_episodes: int = config.EVAL_EPISODES,
) -> tuple[float, float]:
    """Evaluate a saved policy headlessly and print average metrics."""
    zip_path = policy_path.with_suffix(".zip")
    if not zip_path.exists():
        raise FileNotFoundError(
            f"Policy not found at {zip_path}. Run z_unitree_rl/train.py first."
        )

    env = G1StandEnv()
    try:
        policy = PPO.load(str(policy_path), env=env)
        lengths = []
        rewards = []

        for idx in range(1, num_episodes + 1):
            ep_len, ep_rew = run_episode(env, policy)
            lengths.append(ep_len)
            rewards.append(ep_rew)
            print(
                f"Episode {idx}/{num_episodes}: "
                f"length={ep_len}, reward={ep_rew:.2f}"
            )

        avg_len = float(np.mean(lengths))
        avg_rew = float(np.mean(rewards))
        print(f"Average length: {avg_len:.2f} | Average reward: {avg_rew:.2f}")
        return avg_len, avg_rew
    finally:
        env.close()


if __name__ == "__main__":
    evaluate()
