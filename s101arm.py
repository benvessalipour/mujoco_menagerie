import time
import mujoco
import mujoco.viewer
import numpy as np

XML = """
<mujoco model="cartpole_1d">
  <option timestep="0.002" gravity="0 0 -9.81"/>

  <worldbody>
    <light pos="0 -1.5 1.5" dir="0 1.5 -1.5"/>
    <geom name="floor" type="plane" size="3 0.5 0.1" rgba="0.85 0.85 0.85 1"/>
    <geom name="rail" type="box" pos="0 0 0.05" size="1.5 0.02 0.01" contype="0" conaffinity="0" rgba="0.4 0.4 0.45 1"/>

    <body name="cart" pos="0 0 0.08">
      <joint name="slider" type="slide" axis="1 0 0" damping="0.5"/>
      <geom type="box" size="0.12 0.08 0.04" mass="1.0" rgba="0.2 0.5 0.85 1"/>

      <body name="pole" pos="0 0 0.04">
        <joint name="hinge" type="hinge" axis="0 1 0" damping="0.01"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.5" size="0.015" mass="0.2" rgba="0.9 0.25 0.2 1"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor name="cart_force" joint="slider" gear="1"/>
  </actuator>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

slider_qpos = int(np.asarray(model.joint("slider").qposadr).item())
slider_dof = int(np.asarray(model.joint("slider").dofadr).item())
hinge_qpos = int(np.asarray(model.joint("hinge").qposadr).item())
hinge_dof = int(np.asarray(model.joint("hinge").dofadr).item())

data.qpos[hinge_qpos] = 0.15
dt = model.opt.timestep

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        step_start = time.perf_counter()

        x = float(data.qpos[slider_qpos])
        dx = float(data.qvel[slider_dof])
        theta = float(data.qpos[hinge_qpos])
        dtheta = float(data.qvel[hinge_dof])

        u = 60.0 * theta + 10.0 * dtheta + 8.0 * x + 6.0 * dx
        data.ctrl[0] = float(np.clip(u, -80.0, 80.0))

        mujoco.mj_step(model, data)
        viewer.sync()

        elapsed = time.perf_counter() - step_start
        if dt > elapsed:
            time.sleep(dt - elapsed)