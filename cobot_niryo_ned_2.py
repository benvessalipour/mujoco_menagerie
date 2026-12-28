import math
import time
import mujoco
import mujoco.viewer
import numpy as np

# Matrice M, all joint angles zero
M = np.matrix([[1, 0, 0, 6.5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

# Forward kinematics, angels in radians
def vwl():
  pass

XML = """
<mujoco model="niryo_ned2_planar_3dof">
  <compiler angle="radian" inertiafromgeom="true"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>

  <asset>
    <material name="base_mat" rgba="0.2 0.22 0.25 1"/>
    <material name="l1_mat" rgba="0.12 0.45 0.78 1"/>
    <material name="l2_mat" rgba="0.18 0.62 0.45 1"/>
    <material name="l3_mat" rgba="0.85 0.35 0.15 1"/>
  </asset>

  <worldbody>
    <light pos="2 -4 6" dir="-0.2 0.4 -0.9"/>
    <geom name="floor" type="plane" size="12 12 0.1" rgba="0.9 0.91 0.93 1"/>

    <body name="base" pos="0 0 0.2">
      <geom type="cylinder" size="0.12 0.2" pos="0 0 -0.1" material="base_mat"/>

      <!-- Segment 1: L1 = 3.0 m -->
      <body name="link1" pos="0 0 0">
        <joint name="theta1" type="hinge" axis="0 1 0" damping="2.0"/>
        <geom type="capsule" fromto="0 0 0 3.0 0 0" size="0.06" material="l1_mat"/>

        <!-- Segment 2: L2 = 2.5 m -->
        <body name="link2" pos="3.0 0 0">
          <joint name="theta2" type="hinge" axis="0 1 0" damping="1.5"/>
          <geom type="capsule" fromto="0 0 0 2.5 0 0" size="0.05" material="l2_mat"/>

          <!-- Segment 3: L3 = 1.0 m -->
          <body name="link3" pos="2.5 0 0">
            <joint name="theta3" type="hinge" axis="0 1 0" damping="1.0"/>
            <geom type="capsule" fromto="0 0 0 1.0 0 0" size="0.04" material="l3_mat"/>
            <site name="end_effector" pos="1.0 0 0" size="0.08" rgba="0.95 0.75 0.1 1"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="act_theta1" joint="theta1" kp="200"/>
    <position name="act_theta2" joint="theta2" kp="150"/>
    <position name="act_theta3" joint="theta3" kp="100"/>
  </actuator>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = [2.5, 0.0, 1.5]
    viewer.cam.distance = 10.0
    viewer.cam.elevation = -15.0
    viewer.cam.azimuth = 90.0

    t0 = time.time()
    while viewer.is_running():
        t = time.time() - t0
        data.ctrl[0] = -0.5 + 0.4 * math.sin(0.7 * t)
        data.ctrl[1] = 0.6 + 0.4 * math.sin(1.0 * t)
        data.ctrl[2] = -0.3 + 0.5 * math.cos(1.2 * t)

        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(max(0.0, model.opt.timestep - 0.0005))