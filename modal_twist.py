import modal, os
app=modal.App("cube-twist")
img=(modal.Image.debian_slim().pip_install("mujoco","numpy")
     .add_local_dir(os.path.dirname(os.path.abspath(__file__)),"/root/hand"))
@app.function(gpu="T4",image=img,timeout=900)
def search(seed):
    import mujoco,numpy as np,os
    os.chdir("/root/hand")
    m=mujoco.MjModel.from_xml_path('scene_cube27.xml')
    hinges={n:m.jnt_dofadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,f'hinge_{n}')] for n in 'UDRLFB'}
    hq={n:m.jnt_qposadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,f'hinge_{n}')] for n in 'UDRLFB'}
    def run(seq):
        d=mujoco.MjData(m)
        for step in range(3000):
            t=step*m.opt.timestep;k=min(1,t/1.5)
            for i in range(m.nu):
                lo,hi=m.actuator_ctrlrange[i]
                extra=seq[i]*min(1,max(0,t-2)/2) if t>2 else 0
                d.ctrl[i]=lo+(hi-lo)*min(1,max(0,0.25+0.55*k+extra))
            for n,dof in hinges.items():
                gain=0.005 if n=='U' else 0.2
                d.qfrc_applied[dof]=-gain*np.sin(4*d.qpos[hq[n]])
            mujoco.mj_step(m,d)
        cid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'cube_core')
        return float(np.degrees(d.qpos[hq['U']])),d.xpos[cid].tolist()
    rng=np.random.default_rng(seed)
    mean=np.zeros(m.nu);best=(-1e9,0,None)
    for gen in range(12):
        cands=[mean+rng.normal(0,0.4,m.nu) for _ in range(16)]
        scored=[]
        for seq in cands:
            ang,pos=run(seq)
            score=-abs(abs(ang)-90)-max(0,0.05-pos[2])*500
            scored.append((score,ang,seq))
            if score>best[0]:best=(score,ang,seq.tolist())
        scored.sort(key=lambda x:-x[0])
        mean=np.mean([s[2] for s in scored[:4]],axis=0)
        print(seed,gen,round(scored[0][1],1),flush=True)
    return best
@app.local_entrypoint()
def main():
    results=list(search.map(range(4)))
    for r in results:print(r[0],r[1])
    import json;json.dump(results,open('twist_results.json','w'))
