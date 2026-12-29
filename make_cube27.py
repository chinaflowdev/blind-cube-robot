# Generate 27-body cube MJCF fragment: core + 6 center hinges + 20 cubelets on ball joints
faces=[('U',0,0,1),('D',0,0,-1),('R',1,0,0),('L',-1,0,0),('F',0,-1,0),('B',0,1,0)]
cols={'U':'0.95 0.95 0.95 1','D':'0.95 0.8 0.1 1','R':'0.85 0.15 0.15 1','L':'0.95 0.5 0.1 1','F':'0.1 0.65 0.3 1','B':'0.1 0.25 0.8 1'}
s=0.03
out=['<body name="cube_core" pos="0.46 0 0.02">','<freejoint name="cube_free"/>',
     '<geom type="sphere" size="0.02" rgba="0.2 0.2 0.25 1" density="800"/>']
# centers
for name,ax,ay,az in faces:
    out.append(f'<body name="center_{name}" pos="{ax*s} {ay*s} {az*s}">')
    out.append(f'<joint name="hinge_{name}" type="hinge" axis="{ax} {ay} {az}" damping="0.005" frictionloss="0.001"/>')
    out.append(f'<geom type="box" size="0.014 0.014 0.014" rgba="{cols[name]}" condim="6" friction="1.2 0.1 0.01" density="600"/>')
    out.append('</body>')
# edges+corners ball joints anchored at core center: body at offset, joint pos = -offset
for x in(-1,0,1):
 for y in(-1,0,1):
  for z in(-1,0,1):
    n=sum(1 for v in(x,y,z) if v)
    if n<2:continue
    # color by dominant face
    col=cols['U'] if z==1 else cols['D'] if z==-1 else cols['R'] if x==1 else cols['L']
    out.append(f'<body name="cubie_{x}_{y}_{z}" pos="{x*s} {y*s} {z*s}">')
    out.append(f'<joint name="ball_{x}_{y}_{z}" type="ball" pos="{-x*s} {-y*s} {-z*s}" damping="0.01"/>')
    out.append(f'<geom type="box" size="0.014 0.014 0.014" rgba="{col}" condim="6" friction="1.2 0.1 0.01" density="600"/>')
    out.append('</body>')
out.append('</body>')
xml=f'''<mujoco model="shadow hand cube27">
  <include file="right_hand.xml"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <light pos="0.3 0 1"/>
    <geom name="floor" pos="0 0 -0.12" size="0 0 0.05" type="plane" rgba="0.18 0.2 0.25 1"/>
    {chr(10).join(out)}
  </worldbody>
</mujoco>'''
open('scene_cube27.xml','w').write(xml)
print('written')
