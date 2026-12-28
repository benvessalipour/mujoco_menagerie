"""Gymnasium environment for Unitree G1 standing in MuJoCo."""

from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

import config


class G1StandEnv(gym.Env):
    """Standing task environment for the Unitree G1 using joint PD control."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        xml_path: str | Path = config.XML_PATH,
        max_steps: int | None = config.MAX_STEPS,
    ) -> None:
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.max_steps = max_steps

        self.home_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_KEY, "home"
        )
        self.torso_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link"
        )

        # Map each joint actuator to its qpos/qvel index and configure torque mode.
        joint_ids = self.model.actuator_trnid[:, 0]
        self._qpos_idx = self.model.jnt_qposadr[joint_ids]
        self._dof_idx = self.model.jnt_dofadr[joint_ids]
        self._torque_low = self.model.actuator_forcerange[:, 0].copy()
        self._torque_high = self.model.actuator_forcerange[:, 1].copy()
        self._configure_torque_actuators()

        self.q_ref = np.zeros(self.model.nu, dtype=np.float64)
        self.target_z = 0.0
        self._prev_action = np.zeros(self.model.nu, dtype=np.float32)
        self._step_count = 0

        obs_dim = (self.model.nq - 2) + self.model.nv
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.model.nu,), dtype=np.float32
        )

    def _configure_torque_actuators(self) -> None:
        """Convert position actuators to direct torque actuators within forcerange."""
        self.model.actuator_gaintype[:] = mujoco.mjtGain.mjGAIN_FIXED
        self.model.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_NONE
        self.model.actuator_gainprm[:, 0] = 1.0
        self.model.actuator_biasprm[:, :] = 0.0
        self.model.actuator_ctrlrange[:] = self.model.actuator_forcerange
        self.model.actuator_ctrllimited[:] = self.model.actuator_forcelimited

    def _get_obs(self) -> np.ndarray:
        return np.concatenate(
            [self.data.qpos[2:], self.data.qvel]
        ).astype(np.float32)

    def _is_terminated(self) -> bool:
        torso_z = float(self.data.xpos[self.torso_id, 2])
        torso_up_z = float(self.data.xmat[self.torso_id, 8])
        if config.TERMINATE_AFTER_FALL == True:
            return bool(
                torso_z < config.MIN_HEIGHT
                or torso_z > config.MAX_HEIGHT
                or torso_up_z < config.MIN_UPRIGHT_Z
            )
        else:
            return False

    def _compute_reward(self, action: np.ndarray, terminated: bool) -> float:
        if terminated:
            return 0.0

        torso_z = float(self.data.xpos[self.torso_id, 2])
        torso_up_z = float(self.data.xmat[self.torso_id, 8])

        upright_reward = float(np.exp(-config.TILT_SCALE * (1.0 - torso_up_z)))
        height_err = torso_z - self.target_z
        height_reward = float(np.exp(-config.HEIGHT_SCALE * (height_err ** 2)))
        base_reward = (
            config.UPRIGHT_WEIGHT * upright_reward
            + config.HEIGHT_WEIGHT * height_reward
        )

        qd = self.data.qvel[self._dof_idx]
        vel_penalty = config.VEL_PENALTY_WEIGHT * float(np.sum(np.square(qd)))
        action_penalty = config.ACTION_PENALTY_WEIGHT * float(
            np.sum(np.square(action))
        )
        rate_penalty = config.ACTION_RATE_PENALTY_WEIGHT * float(
            np.sum(np.square(action - self._prev_action))
        )
        return base_reward - vel_penalty - action_penalty - rate_penalty

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._step_count = 0
        self._prev_action.fill(0.0)

        if self.home_id >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_id)
        else:
            mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        self.q_ref = self.data.qpos[self._qpos_idx].copy()
        self.target_z = float(self.data.xpos[self.torso_id, 2])
        return self._get_obs(), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        q = self.data.qpos[self._qpos_idx]
        qd = self.data.qvel[self._dof_idx]
        q_target = self.q_ref + config.ACTION_SCALE * action
        torque = config.KP * (q_target - q) - config.KD * qd
        self.data.ctrl[:] = np.clip(torque, self._torque_low, self._torque_high)

        mujoco.mj_step(self.model, self.data)
        self._step_count += 1

        obs = self._get_obs()
        terminated = self._is_terminated()
        truncated = (
            self.max_steps is not None and self._step_count >= self.max_steps
        )
        reward = self._compute_reward(action, terminated)
        self._prev_action = action
        return obs, reward, terminated, truncated, {}
