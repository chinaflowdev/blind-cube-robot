import numpy as np
COLORS={'U':(240,240,240),'R':(200,30,30),'F':(30,160,60),'D':(240,200,30),'L':(240,120,20),'B':(30,60,200)}
def render(state,brightness=1.0,gain=(1,1,1),noise=0,seed=0):
    rng=np.random.default_rng(seed)
    faces=[]
    for f in range(6):
        img=np.zeros((90,90,3),float)
        for i in range(9):
            c=np.array(COLORS[state[f*9+i]],float)*brightness*np.array(gain)
            r,cc=divmod(i,3)
            img[r*30:(r+1)*30,cc*30:(cc+1)*30]=c
        if noise:img+=rng.normal(0,noise,img.shape)
        faces.append(np.clip(img,0,255))
    return faces
def recognize(faces):
    # center calibration: centers are known faces URFDLB
    protos=[]
    for f in range(6):
        protos.append(faces[f][40:50,40:50].reshape(-1,3).mean(0))
    protos=np.array(protos)
    # normalize by luminance
    def norm(x):
        x=np.asarray(x,float);return x/(x.mean()+1e-6)
    pn=np.array([norm(p) for p in protos])
    out=''
    for f in range(6):
        for i in range(9):
            r,cc=divmod(i,3)
            patch=faces[f][r*30+10:r*30+20,cc*30+10:cc*30+20].reshape(-1,3).mean(0)
            d=np.linalg.norm(pn-norm(patch),axis=1)
            out+='URFDLB'[int(np.argmin(d))]
    return out
