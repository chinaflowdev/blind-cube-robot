import sys;sys.path.insert(0,'pylib')
import mujoco, numpy as np
# Three cube layers (bottom/mid/top), each on its own hinge (axis Z).
# A dexterous finger pushes each layer's tab by contact, one layer at a time:
# palm slides vertically to the layer, approaches, finger curls to push,
# palm retracts before the finger uncurls (ratchet, no pull-back).
# No actuator on the layer hinges -- rotation is contact-driven only.

LAYER_Z = {'bottom': 0.34, 'mid': 0.47, 'top': 0.60}
COLORS = {'bottom': '0.95 0.8 0.1 1', 'mid': '0.9 0.9 0.9 1', 'top': '0.85 0.15 0.15 1'}

def layer_xml(name, z):
    return f'''
  <body name="{name}" pos="0 0 {z}">
    <joint name="{name}_hinge" type="hinge" axis="0 0 1" damping="0.5" frictionloss="0.2"/>
    <geom type="box" size="0.15 0.15 0.05" rgba="{COLORS[name]}" contype="1" conaffinity="2"/>
    <geom name="{name}_tab" type="box" size="0.03 0.02 0.04" pos="0.17 -0.10 0" rgba="0.2 0.2 0.25 1" contype="1" conaffinity="2"/>
  </body>'''

xml = f'''
<mujoco>
 <option timestep="0.002" gravity="0 0 -9.81"/>
 <default><geom friction="1.2 0.1 0.01" density="800"/></default>
 <worldbody>
  <light pos="0 -1 2"/>
  <geom name="floor" type="plane" size="2 2 0.1" rgba="0.15 0.16 0.2 1"/>
  {layer_xml('bottom', LAYER_Z['bottom'])}
  {layer_xml('mid', LAYER_Z['mid'])}
  {layer_xml('top', LAYER_Z['top'])}
  <body name="palm" pos="0.42 -0.28 {LAYER_Z['top']}">
    <joint name="palm_z" type="slide" axis="0 0 1" range="-0.32 0.05" damping="2"/>
    <joint name="palm_x" type="slide" axis="1 0 0" range="-0.05 0.25" damping="2"/>
    <geom type="box" mass="0.2" size="0.05 0.14 0.16" rgba="0.85 0.88 0.92 1" contype="4" conaffinity="0"/>
    <body name="finger1" pos="-0.05 0.08 0">
      <joint name="f1" type="hinge" axis="0 0 1" range="-1.2 1.2" damping="0.01"/>
      <geom type="capsule" mass="0.05" size="0.022" fromto="0 0 0 -0.16 0.02 0" rgba="0.9 0.9 0.95 1" contype="2" conaffinity="1"/>
      <body name="finger1_tip" pos="-0.16 0.02 0">
        <joint name="f1t" type="hinge" axis="0 0 1" range="-1.4 1.4" damping="0.01"/>
        <geom type="capsule" mass="0.04" size="0.02" fromto="0 0 0 -0.13 0.05 0" rgba="0.25 0.28 0.35 1" contype="2" conaffinity="1"/>
      </body>
    </body>
    <body name="finger2" pos="-0.05 -0.08 0">
      <joint name="f2" type="hinge" axis="0 0 1" range="-1.2 1.2" damping="0.01"/>
      <geom type="capsule" mass="0.05" size="0.022" fromto="0 0 0 -0.16 -0.02 0" rgba="0.9 0.9 0.95 1" contype="2" conaffinity="1"/>
    </body>
  </body>
 </worldbody>
 <actuator>
  <position joint="palm_z" kp="900" kv="90" ctrlrange="-0.32 0.05"/>
  <position joint="palm_x" kp="900" kv="90" ctrlrange="-0.05 0.25"/>
  <position joint="f1" kp="25" ctrlrange="-1.2 1.2"/>
  <position joint="f1t" kp="25" ctrlrange="-1.4 1.4"/>
  <position joint="f2" kp="25" ctrlrange="-1.2 1.2"/>
 </actuator>
</mujoco>'''

model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
# qpos: bottom, mid, top hinges, palm_z, palm_x, f1, f1t, f2
HINGE = {'bottom': 0, 'mid': 1, 'top': 2}
# ctrl: palm_z, palm_x, f1, f1t, f2

def smooth(a, b, u):
    u = min(1.0, max(0.0, u)); u = u * u * (3 - 2 * u)
    return a + (b - a) * u

def run_segment(duration, ctrl_fn):
    steps = int(duration / model.opt.timestep)
    for i in range(steps):
        data.ctrl[:] = ctrl_fn(i / steps)
        mujoco.mj_step(model, data)

def push_layer(name, pushes=2):
    z_target = LAYER_Z[name] - LAYER_Z['top']
    z_start = data.qpos[3]
    # move palm to layer height, retracted in x, fingers open
    run_segment(0.6, lambda u: [smooth(z_start, z_target, u), 0.18, 0.3, 0.3, -0.2])
    for p in range(pushes):
        ang = np.degrees(data.qpos[HINGE[name]])
        if ang >= 88:
            break
        # approach
        run_segment(0.7, lambda u: [z_target, smooth(0.18, 0.02, u), 0.3, 0.3, -0.2])
        # finger curl sweep pushes the tab
        run_segment(1.6, lambda u: [z_target, 0.02,
                                     smooth(0.3, -0.95, u),
                                     smooth(0.3, -1.08, u),
                                     smooth(-0.2, 0.5, u)])
        # retract palm before uncurling so the finger does not pull the layer back
        run_segment(0.5, lambda u: [z_target, smooth(0.02, 0.18, u), -0.95, -1.08, 0.5])
        # uncurl while retracted
        run_segment(0.45, lambda u: [z_target, 0.18,
                                     smooth(-0.95, 0.3, u),
                                     smooth(-1.08, 0.3, u),
                                     smooth(0.5, -0.2, u)])
        print(f"  {name} push {p+1}: angle {np.degrees(data.qpos[HINGE[name]]):.1f} deg, contacts {data.ncon}")
    # settle
    run_segment(0.5, lambda u: [z_target, 0.18, 0.3, 0.3, -0.2])

if __name__ == '__main__':
    for name in ['top', 'mid', 'bottom']:
        print(f"pushing {name} layer (z={LAYER_Z[name]})")
        push_layer(name)
        print(f"{name} final angle: {np.degrees(data.qpos[HINGE[name]]):.1f} deg")
    print("=== final layer angles (deg) ===")
    for name in ['top', 'mid', 'bottom']:
        print(f"{name}: {np.degrees(data.qpos[HINGE[name]]):.1f}")
