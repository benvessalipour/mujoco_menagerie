import time
import mujoco
import mujoco.viewer
import numpy as np

from train import DoubleCartPoleEnv


def main():
    weights = np.load("policy_weights.npy")
    env = DoubleCartPoleEnv(max_steps=2000, frame_skip=1)
    rng = np.random.default_rng(0)
    obs = env.reset(rng)
    dt = env.model.opt.timestep

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            t0 = time.perf_counter()

            action = float(np.clip(weights @ obs, -200.0, 200.0))
            obs, _, done = env.step(action)
            if done:
                obs = env.reset(rng)

            viewer.sync()
            sleep_s = dt - (time.perf_counter() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)


if __name__ == "__main__":
    main()