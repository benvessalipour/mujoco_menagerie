"""Gymnasium-compatible 1D Double Cart-Pole MuJoCo environment with lag, noise, and configurable rewards."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from src.buffers import FIFOLagBuffer, apply_obs_noise
from src.config import EnvConfig
from src.normalization import ObservationNormalizer, scale_action
from src.rewards import DenseShapedReward, RewardContext, build_reward_fn

DOUBLE_CARTPOLE_XML = """
<mujoco model="double_cartpole_1d">
  <option timestep="{timestep}" gravity="0 0 -9.81"/>

  <worldbody>
    <light pos="0 -2.0 2.0" dir="0 2.0 -2.0"/>
    <geom name="floor" type="plane" size="5 0.5 0.1" rgba="0.85 0.85 0.85 1"/>
    <geom name="rail" type="box" pos="0 0 0.05" size="2.5 0.02 0.01" contype="0" conaffinity="0" rgba="0.4 0.4 0.45 1"/>

    <body name="cart" pos="0 0 0.08">
      <joint name="slider" type="slide" axis="1 0 0" damping="0.2"/>
      <geom type="box" size="0.14 0.08 0.04" mass="1.5" rgba="0.2 0.5 0.85 1"/>

      <body name="pole1" pos="0 0 0.04">
        <joint name="hinge1" type="hinge" axis="0 1 0" damping="0.01"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.35" size="0.015" mass="0.25" rgba="0.9 0.25 0.2 1"/>

        <body name="pole2" pos="0 0 0.35">
          <joint name="hinge2" type="hinge" axis="0 1 0" damping="0.01"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.35" size="0.013" mass="0.2" rgba="0.95 0.65 0.1 1"/>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor name="cart_force" joint="slider" gear="1" ctrllimited="true" ctrlrange="-{action_limit} {action_limit}"/>
  </actuator>
</mujoco>
"""


class DoubleCartPoleEnv(gym.Env):
    """1D Double Cart-Pole MuJoCo environment with action/observation lag, sensor noise, and reward options."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        config: EnvConfig | None = None,
        normalizer: ObservationNormalizer | None = None,
        render_mode: str | None = None,
    ):
        super().__init__()
        self.config = config if config is not None else EnvConfig()
        self.render_mode = render_mode

        xml = DOUBLE_CARTPOLE_XML.format(
            timestep=self.config.timestep,
            action_limit=self.config.action_limit,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.metadata["render_fps"] = int(round(1.0 / self.dt))

        self.q_slider = int(np.asarray(self.model.joint("slider").qposadr).item())
        self.d_slider = int(np.asarray(self.model.joint("slider").dofadr).item())
        self.q_h1 = int(np.asarray(self.model.joint("hinge1").qposadr).item())
        self.d_h1 = int(np.asarray(self.model.joint("hinge1").dofadr).item())
        self.q_h2 = int(np.asarray(self.model.joint("hinge2").qposadr).item())
        self.d_h2 = int(np.asarray(self.model.joint("hinge2").dofadr).item())

        self.action_lag_steps = self.config.resolved_action_lag_steps
        self.obs_lag_steps = self.config.resolved_obs_lag_steps
        self.action_buffer = FIFOLagBuffer(self.action_lag_steps, shape=(), dtype=np.float64)
        self.obs_buffer = FIFOLagBuffer(self.obs_lag_steps, shape=(6,), dtype=np.float64)

        self.reward_fn = build_reward_fn(self.config.reward_type, **self.config.reward_params)
        self._canonical_dense_fn = DenseShapedReward()
        self.normalizer = (
            normalizer
            if normalizer is not None
            else ObservationNormalizer(mode=self.config.obs_norm_mode, obs_dim=6)
        )

        act_bound = 1.0 if self.config.normalize_action else float(self.config.action_limit)
        self.action_space = spaces.Box(
            low=np.array([-act_bound], dtype=np.float32),
            high=np.array([act_bound], dtype=np.float32),
            dtype=np.float32,
        )
        obs_bound = 10.0 if self.normalizer.mode != "none" else np.inf
        self.observation_space = spaces.Box(
            low=-obs_bound,
            high=obs_bound,
            shape=(6,),
            dtype=np.float32,
        )

        self.steps = 0
        self._prev_applied_action = 0.0
        self._prev_true_obs = np.zeros(6, dtype=np.float64)
        self._rng = np.random.default_rng(0)
        self._renderer: mujoco.Renderer | None = None

    @property
    def dt(self) -> float:
        """Control interval in seconds."""
        return float(self.model.opt.timestep) * int(self.config.frame_skip)

    def get_true_state(self) -> np.ndarray:
        """Return the unlagged, noiseless physical state [x, dx, th1, dth1, th2, dth2]."""
        return np.array(
            [
                float(self.data.qpos[self.q_slider]),
                float(self.data.qvel[self.d_slider]),
                float(self.data.qpos[self.q_h1]),
                float(self.data.qvel[self.d_h1]),
                float(self.data.qpos[self.q_h2]),
                float(self.data.qvel[self.d_h2]),
            ],
            dtype=np.float64,
        )

    def _observe(self, true_state: np.ndarray, update_norm: bool) -> tuple[np.ndarray, np.ndarray]:
        """Apply observation FIFO lag, sensor noise, and normalization."""
        delayed = self.obs_buffer.push_and_pop(true_state)
        noisy = apply_obs_noise(delayed, self.config.obs_noise_std, self._rng)
        normed = self.normalizer.normalize(noisy, update=update_norm)
        return normed.astype(np.float32), noisy

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        mujoco.mj_resetData(self.model, self.data)
        self.steps = 0
        self._prev_applied_action = 0.0

        options = options or {}
        if "state" in options:
            state = np.asarray(options["state"], dtype=np.float64).reshape(6)
            self.data.qpos[self.q_slider] = state[0]
            self.data.qvel[self.d_slider] = state[1]
            self.data.qpos[self.q_h1] = state[2]
            self.data.qvel[self.d_h1] = state[3]
            self.data.qpos[self.q_h2] = state[4]
            self.data.qvel[self.d_h2] = state[5]
        else:
            x_r = float(options.get("init_x_range", self.config.init_x_range))
            th1_r = float(options.get("init_th1_range", self.config.init_th1_range))
            th2_r = float(options.get("init_th2_range", self.config.init_th2_range))
            vel_r = float(options.get("init_vel_range", self.config.init_vel_range))

            self.data.qpos[self.q_slider] = self._rng.uniform(-x_r, x_r)
            self.data.qpos[self.q_h1] = self._rng.uniform(-th1_r, th1_r)
            self.data.qpos[self.q_h2] = self._rng.uniform(-th2_r, th2_r)
            if vel_r > 0.0:
                self.data.qvel[self.d_slider] = self._rng.uniform(-vel_r, vel_r)
                self.data.qvel[self.d_h1] = self._rng.uniform(-vel_r, vel_r)
                self.data.qvel[self.d_h2] = self._rng.uniform(-vel_r, vel_r)

        mujoco.mj_forward(self.model, self.data)
        true_state = self.get_true_state()
        self._prev_true_obs = true_state.copy()

        self.action_buffer.reset(0.0)
        self.obs_buffer.reset(true_state)

        noisy_initial = apply_obs_noise(true_state, self.config.obs_noise_std, self._rng)
        obs = self.normalizer.normalize(noisy_initial, update=True).astype(np.float32)

        info = {
            "true_state": true_state.copy(),
            "delayed_noisy_state": noisy_initial.copy(),
            "dt": self.dt,
            "action_lag_steps": self.action_lag_steps,
            "obs_lag_steps": self.obs_lag_steps,
        }
        return obs, info

    def step(self, action: np.ndarray | float) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        commanded_phys = scale_action(action, self.config.action_limit, self.config.normalize_action)
        applied_phys = float(self.action_buffer.push_and_pop(commanded_phys))
        applied_phys = float(np.clip(applied_phys, -self.config.action_limit, self.config.action_limit))

        self.data.ctrl[0] = applied_phys
        for _ in range(self.config.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1

        true_state = self.get_true_state()
        x, dx, th1, dth1, th2, dth2 = true_state

        terminated = bool(
            abs(x) > self.config.x_threshold
            or abs(th1) > self.config.th1_threshold
            or abs(th2) > self.config.th2_threshold
        )
        truncated = bool(self.steps >= self.config.max_steps and not terminated)

        ctx = RewardContext(
            obs=self._prev_true_obs,
            next_obs=true_state,
            commanded_action=commanded_phys,
            applied_action=applied_phys,
            prev_applied_action=self._prev_applied_action,
            terminated=terminated,
            truncated=truncated,
            step_idx=self.steps,
            dt=self.dt,
        )
        reward = float(self.reward_fn(ctx))
        canonical_dense_reward = float(self._canonical_dense_fn(ctx))

        self._prev_applied_action = applied_phys
        self._prev_true_obs = true_state.copy()

        obs, noisy_delayed = self._observe(true_state, update_norm=True)

        info: dict[str, Any] = {
            "true_state": true_state.copy(),
            "delayed_noisy_state": noisy_delayed.copy(),
            "commanded_action": commanded_phys,
            "applied_action": applied_phys,
            "canonical_dense_reward": canonical_dense_reward,
            "cart_abs_x": abs(float(x)),
            "angle_error": abs(float(th1)) + abs(float(th2)),
            "control_effort": (applied_phys**2) * self.dt,
            "survival_steps": self.steps,
            "survival_time_s": self.steps * self.dt,
            "dt": self.dt,
            "terminated": terminated,
            "truncated": truncated,
        }
        return obs, reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        self._renderer.update_scene(self.data)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        super().close()


def make_env(
    config: EnvConfig,
    seed: int | None = None,
    normalizer: ObservationNormalizer | None = None,
    eval_mode: bool = False,
) -> DoubleCartPoleEnv:
    """Construct a seeded DoubleCartPoleEnv with consistent normalization and lag settings."""
    norm = (
        normalizer
        if normalizer is not None
        else ObservationNormalizer(mode=config.obs_norm_mode, obs_dim=6)
    )
    if eval_mode:
        norm.set_training(False)
    env = DoubleCartPoleEnv(config=config, normalizer=norm)
    if seed is not None:
        env.reset(seed=seed)
    return env
