import mujoco,numpy as np,json,os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
def build():
    if not (os.path.exists('panda/panda_nohand.xml') and os.path.exists('shadow_hand/right_hand.xml')):
        import fetch_models
    spec=mujoco.MjSpec.from_file('panda/panda_nohand.xml')
    spec.worldbody.add_geom(name='floor',type=mujoco.mjtGeom.mjGEOM_PLANE,size=[0,0,0.05],pos=[0,0,-0.12],rgba=[0.18,0.2,0.25,1])
    hand=mujoco.MjSpec.from_file('shadow_hand/right_hand.xml')
    frame=spec.body('attachment').add_frame(pos=[0,0,0],quat=[0.7071,0,-0.7071,0])
    spec.attach(hand,frame=frame,prefix='h_')
    cube_xml=open('shadow_hand/scene_cube27_nofloor.xml').read()
    frag=cube_xml[cube_xml.index('<body name="cube_core"'):cube_xml.index('</worldbody>')]
    cube_spec=mujoco.MjSpec.from_string(f'<mujoco><worldbody>{frag}</worldbody></mujoco>')
    spec.attach(cube_spec,frame=spec.worldbody.add_frame(pos=[0.1,0,0.35]),prefix='c_')
    return spec.compile()
if __name__=='__main__':
    m=build();d=mujoco.MjData(m);frames=[]
    for step in range(3000):
        t=step*m.opt.timestep
        d.ctrl[0]=0.4*np.sin(t*0.8);d.ctrl[1]=-0.3+0.2*np.sin(t)
        for i in range(7,m.nu):
            lo,hi=m.actuator_ctrlrange[i]
            d.ctrl[i]=lo+(hi-lo)*min(1,0.25+0.55*t/1.5)
        mujoco.mj_step(m,d)
        if step%15==0:frames.append({'xpos':d.xpos.tolist(),'xquat':d.xquat.tolist(),'ncon':int(d.ncon)})
    # export geoms
    geoms=[];meshes={}
    for i in range(m.ngeom):
        gt=int(m.geom_type[i])
        if gt==0:continue
        if gt==7 and not (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_MESH,int(m.geom_dataid[i])) or '').startswith('h_'):continue
        if not (m.geom_group[i]==2 or (gt==6 and m.geom_group[i]==0)):continue
        g={'type':gt,'body':int(m.geom_bodyid[i]),'pos':m.geom_pos[i].tolist(),'quat':m.geom_quat[i].tolist(),
           'size':m.geom_size[i].tolist(),'rgba':m.geom_rgba[i].tolist()}
        if gt==7:  # mesh
            mid=int(m.geom_dataid[i])
            name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_MESH,mid) or str(mid)
            g['mesh']=name
            if name not in meshes:
                va,vn=m.mesh_vertadr[mid],m.mesh_vertnum[mid]
                fa,fn=m.mesh_faceadr[mid],m.mesh_facenum[mid]
                meshes[name]={'v':[[round(float(x),5) for x in v] for v in m.mesh_vert[va:va+vn]],
                              'f':m.mesh_face[fa:fa+fn].tolist()}
        geoms.append(g)
    json.dump({'geoms':geoms,'meshes':meshes,'frames':frames},open('arm_replay_data.json','w'))
    print('bodies',m.nbody,'geoms',len(geoms),'meshes',len(meshes),'frames',len(frames),'contacts',d.ncon)
