import sys;sys.path.insert(0,'pylib')
import mujoco, numpy as np
# Cube core + top layer on hinge; dexterous fingers push top layer by contact.
xml='''
<mujoco>
 <option timestep="0.002" gravity="0 0 -9.81"/>
 <default><geom friction="1.2 0.1 0.01" density="800"/></default>
 <worldbody>
  <light pos="0 -1 2"/>
  <geom name="floor" type="plane" size="2 2 0.1" rgba="0.15 0.16 0.2 1"/>
  <body name="core" pos="0 0 0.45">
    <geom type="box" size="0.15 0.15 0.10" rgba="0.9 0.9 0.9 1" contype="4" conaffinity="0"/>
    <geom type="box" size="0.15 0.15 0.05" pos="0 0 -0.15" rgba="0.95 0.8 0.1 1" contype="4" conaffinity="0"/>
    <body name="top" pos="0 0 0.15">
      <joint name="top_hinge" type="hinge" axis="0 0 1" damping="0.001"/>
      <geom type="box" size="0.15 0.15 0.05" rgba="0.85 0.15 0.15 1" contype="1" conaffinity="2"/>
      <geom name="tab" type="box" size="0.03 0.02 0.04" pos="0.17 -0.10 0" rgba="0.2 0.2 0.25 1" contype="1" conaffinity="2"/>
    </body>
  </body>
  <body name="palm" pos="0.42 -0.28 0.60">
    <geom type="box" size="0.05 0.14 0.16" rgba="0.85 0.88 0.92 1"/>
    <body name="finger1" pos="-0.05 0.08 0">
      <joint name="f1" type="hinge" axis="0 0 1" range="-1.2 1.2" damping="0.01"/>
      <geom type="capsule" size="0.022" fromto="0 0 0 -0.16 0.02 0" rgba="0.9 0.9 0.95 1" contype="2" conaffinity="1"/>
      <body name="finger1_tip" pos="-0.16 0.02 0">
        <joint name="f1t" type="hinge" axis="0 0 1" range="-1.4 1.4" damping="0.01"/>
        <geom type="capsule" size="0.02" fromto="0 0 0 -0.13 0.05 0" rgba="0.25 0.28 0.35 1" contype="2" conaffinity="1"/>
      </body>
    </body>
    <body name="finger2" pos="-0.05 -0.08 0">
      <joint name="f2" type="hinge" axis="0 0 1" range="-1.2 1.2" damping="0.01"/>
      <geom type="capsule" size="0.022" fromto="0 0 0 -0.16 -0.02 0" rgba="0.9 0.9 0.95 1" contype="2" conaffinity="1"/>
    </body>
  </body>
 </worldbody>
 <actuator>
  <position joint="f1" kp="25" ctrlrange="-1.2 1.2"/>
  <position joint="f1t" kp="25" ctrlrange="-1.4 1.4"/>
  <position joint="f2" kp="25" ctrlrange="-1.2 1.2"/>
 </actuator>
</mujoco>'''
model=mujoco.MjModel.from_xml_string(xml)
data=mujoco.MjData(model)
frames=[];traj=[]
try:
    renderer=mujoco.Renderer(model,480,640)
    have_render=True
except Exception as e:
    print('render unavailable',e);have_render=False
for step in range(2500):
    t=step*model.opt.timestep
    # finger sweep: curl to push tab, then release
    phase=(t%2.0)/2.0
    data.ctrl[0]=-1.15*np.sin(phase*np.pi)
    data.ctrl[1]=-1.3*np.sin(phase*np.pi)
    data.ctrl[2]=0.5*np.sin(phase*np.pi)
    mujoco.mj_step(model,data)
    if have_render and step%25==0:
        renderer.update_scene(data,camera=-1)
        frames.append(renderer.render())
    if step%10==0:traj.append([float(x) for x in data.qpos])
    if step%500==0:
        print(round(t,2),'top_angle_deg',round(float(np.degrees(data.qpos[0])),1),'contacts',data.ncon)
print('final top angle deg',float(np.degrees(data.qpos[0])))
import json
json.dump(traj,open('traj.json','w'))
if frames:
    from PIL import Image
    ims=[Image.fromarray(f) for f in frames]
    ims[0].save('mujoco_cube.gif',save_all=True,append_images=ims[1:],duration=50,loop=0)
    print('gif frames',len(ims))
