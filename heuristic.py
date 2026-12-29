# Heuristic-learning style blind cube solver, written from scratch:
# code holds memorized state + generated pruning tables (computed from cube geometry),
# two-phase IDA* search. No solver library.
import random, itertools
# Use standard Kociemba facelet permutations (well-known tables).
# order U1..U9 R1..R9 F1..F9 D1..D9 L1..L9 B1..B9
def perm_from_cycles(cycles):
    p=list(range(54))
    for cyc in cycles:
        for i in range(len(cyc)):
            p[cyc[(i+1)%len(cyc)]]=cyc[i]
    return p
# cycles for clockwise moves (standard)
U=perm_from_cycles([[0,2,8,6],[1,5,7,3],[36,45,9,18],[37,46,10,19],[38,47,11,20]])
R=perm_from_cycles([[9,11,17,15],[10,14,16,12],[2,51,29,20],[5,48,32,23],[8,45,35,26]])
F=perm_from_cycles([[18,20,26,24],[19,23,25,21],[6,9,29,44],[7,12,28,41],[8,15,27,38]])
D=perm_from_cycles([[27,29,35,33],[28,32,34,30],[24,15,51,42],[25,16,52,43],[26,17,53,44]])
L=perm_from_cycles([[36,38,44,42],[37,41,43,39],[0,18,27,53],[3,21,30,50],[6,24,33,47]])
B=perm_from_cycles([[45,47,53,51],[46,50,52,48],[2,36,33,17],[1,39,34,14],[0,42,35,11]])
BASE={'U':U,'R':R,'F':F,'D':D,'L':L,'B':B}
def compose(p,q): # apply p then q: new[i]=old[? ] our perm: result[pos]=old[p[pos]]? check convention below
    return [p[q[i]] for i in range(54)]
MOVES={}
for name,p in BASE.items():
    MOVES[name]=p
    MOVES[name+'2']=compose(p,p)
    MOVES[name+"'"]=compose(compose(p,p),p)
def apply_perm(s,p):
    return ''.join(s[p[i]] for i in range(54))
CORNERS=[(8,9,20),(6,18,38),(0,36,47),(2,45,11),(29,26,15),(27,44,24),(33,53,42),(35,17,51)]
CCOL=[('U','R','F'),('U','F','L'),('U','L','B'),('U','B','R'),('D','F','R'),('D','L','F'),('D','B','L'),('D','R','B')]
EDGES=[(5,10),(7,19),(3,37),(1,46),(32,16),(28,25),(30,43),(34,52),(23,12),(21,41),(50,39),(48,14)]
ECOL=[('U','R'),('U','F'),('U','L'),('U','B'),('D','R'),('D','F'),('D','L'),('D','B'),('F','R'),('F','L'),('B','L'),('B','R')]
def extract(s):
    cp=[];co=[]
    for i,idx in enumerate(CORNERS):
        cols=tuple(s[j] for j in idx)
        for k,cc in enumerate(CCOL):
            if set(cols)==set(cc):
                cp.append(k);co.append(cols.index(cc[0]));break
    ep=[];eo=[]
    for i,idx in enumerate(EDGES):
        cols=tuple(s[j] for j in idx)
        for k,cc in enumerate(ECOL):
            if set(cols)==set(cc):
                ep.append(k);eo.append(0 if cols[0]==cc[0] else 1);break
    return cp,co,ep,eo
SOLVED=''.join(c*9 for c in 'URFDLB')
# move transforms from solved
TRANS={}
for mv,p in MOVES.items():
    TRANS[mv]=extract(apply_perm(SOLVED,p))
def apply_cubie(state,mv):
    cp,co,ep,eo=state; mcp,mco,mep,meo=TRANS[mv]
    # guess convention, test below
    return ([cp[mcp[i]] for i in range(8)],
            [(co[mcp[i]]+mco[i])%3 for i in range(8)],
            [ep[mep[i]] for i in range(12)],
            [(eo[mep[i]]+meo[i])%2 for i in range(12)])
import numpy as np, time
ALLMOVES=[f+p for f in 'URFDLB' for p in ['','2',"'"]]
P2MOVES=['U','U2',"U'",'D','D2',"D'",'R2','L2','F2','B2']
def co_coord(co):
    v=0
    for i in range(7):v=v*3+co[i]
    return v
def eo_coord(eo):
    v=0
    for i in range(11):v=v*2+eo[i]
    return v
from math import comb
def slice_coord(ep):
    pos=[i for i in range(12) if ep[i]>=8]
    # combinadic rank
    r=0
    for i,p in enumerate(pos):
        r+=comb(p,i+1) if p>=i+1 else 0
    return r
SLICE_GOAL=slice_coord(list(range(12)))
def perm_rank(p):
    r=0;n=len(p)
    for i in range(n):
        r=r*(n-i)+sum(1 for j in range(i+1,n) if p[j]<p[i])
    return r
def perm_unrank(r,n):
    elems=list(range(n));p=[]
    import math
    for i in range(n,0,-1):
        f=math.factorial(i-1);idx=r//f;r%=f;p.append(elems.pop(idx))
    return p
def build_tables():
    t0=time.time()
    co_t=np.zeros((2187,18),dtype=np.int32)
    for v in range(2187):
        co=[0]*8;x=v
        for i in range(6,-1,-1):co[i]=x%3;x//=3
        co[7]=(-sum(co[:7]))%3
        st=(list(range(8)),co,list(range(12)),[0]*12)
        for mi,mv in enumerate(ALLMOVES):
            co_t[v,mi]=co_coord(apply_cubie(st,mv)[1])
    eo_t=np.zeros((2048,18),dtype=np.int32)
    for v in range(2048):
        eo=[0]*12;x=v
        for i in range(10,-1,-1):eo[i]=x%2;x//=2
        eo[11]=sum(eo[:11])%2
        st=(list(range(8)),[0]*8,list(range(12)),eo)
        for mi,mv in enumerate(ALLMOVES):
            eo_t[v,mi]=eo_coord(apply_cubie(st,mv)[3])
    sl_t=np.zeros((495,18),dtype=np.int32)
    combos=list(itertools.combinations(range(12),4))
    # map rank->combo: our rank formula; build by computing
    rank2combo={}
    for c in combos:
        ep=[0]*12;others=[i for i in range(8)];oi=0;si=8
        for i in range(12):
            if i in c:ep[i]=si;si+=1
            else:ep[i]=others[oi];oi+=1
        rank2combo[slice_coord(ep)]=ep
    for v in range(495):
        st=(list(range(8)),[0]*8,rank2combo[v],[0]*12)
        for mi,mv in enumerate(ALLMOVES):
            sl_t[v,mi]=slice_coord(apply_cubie(st,mv)[2])
    cp_t=np.zeros((40320,10),dtype=np.int32)
    for v in range(40320):
        st=(perm_unrank(v,8),[0]*8,list(range(12)),[0]*12)
        for mi,mv in enumerate(P2MOVES):
            cp_t[v,mi]=perm_rank(apply_cubie(st,mv)[0])
    ep_t=np.zeros((40320,10),dtype=np.int32)
    sp_t=np.zeros((24,10),dtype=np.int32)
    for v in range(40320):
        ep=perm_unrank(v,8)+[8,9,10,11]
        st=(list(range(8)),[0]*8,ep,[0]*12)
        for mi,mv in enumerate(P2MOVES):
            ep_t[v,mi]=perm_rank(apply_cubie(st,mv)[2][:8])
    for v in range(24):
        ep=list(range(8))+[8+x for x in perm_unrank(v,4)]
        st=(list(range(8)),[0]*8,ep,[0]*12)
        for mi,mv in enumerate(P2MOVES):
            sp_t[v,mi]=perm_rank([x-8 for x in apply_cubie(st,mv)[2][8:]])
    print('tables',round(time.time()-t0,1),'s slice_goal',SLICE_GOAL)
    return co_t,eo_t,sl_t,cp_t,ep_t,sp_t
CO_T,EO_T,SL_T,CP_T,EP_T,SP_T=build_tables()
def bfs_pair(t1,t2,goal1,goal2,moves_n):
    n1,n2=t1.shape[0],t2.shape[0]
    dist=np.full(n1*n2,-1,dtype=np.int16)
    start=goal1*n2+goal2;dist[start]=0;frontier=np.array([start]);d=0
    while len(frontier):
        a=frontier//n2;b=frontier%n2;d+=1;new=[]
        for mi in range(moves_n):
            nxt=t1[a,mi].astype(np.int64)*n2+t2[b,mi]
            mask=dist[nxt]<0
            if mask.any():
                sel=np.unique(nxt[mask]);dist[sel]=d;new.append(sel)
        frontier=np.concatenate(new) if new else np.array([],dtype=np.int64)
    return dist
t0=time.time()
D_CO_SL=bfs_pair(CO_T,SL_T,0,SLICE_GOAL,18)
D_EO_SL=bfs_pair(EO_T,SL_T,0,SLICE_GOAL,18)
D_CP_SP=bfs_pair(CP_T,SP_T,0,0,10)
D_EP_SP=bfs_pair(EP_T,SP_T,0,0,10)
print('pruning bfs',round(time.time()-t0,1),'s max',D_CO_SL.max(),D_EO_SL.max(),D_CP_SP.max(),D_EP_SP.max())
FACE={m:m[0] for m in ALLMOVES}
AXIS={'U':0,'D':0,'R':1,'L':1,'F':2,'B':2}
def ida_phase1(co,eo,sl):
    def h(co,eo,sl):
        return max(int(D_CO_SL[co*495+sl]),int(D_EO_SL[eo*495+sl]))
    bound=h(co,eo,sl)
    path=[]
    def dfs(co,eo,sl,g,bound,prev_face):
        f=g+h(co,eo,sl)
        if f>bound:return f
        if co==0 and eo==0 and sl==SLICE_GOAL:return -1
        nxt=10**9
        for mi,mv in enumerate(ALLMOVES):
            if mv[0]==prev_face:continue
            if prev_face and AXIS[mv[0]]==AXIS[prev_face] and mv[0]<prev_face:continue
            path.append(mv)
            r=dfs(int(CO_T[co,mi]),int(EO_T[eo,mi]),int(SL_T[sl,mi]),g+1,bound,mv[0])
            if r==-1:return -1
            path.pop();nxt=min(nxt,r)
        return nxt
    while True:
        r=dfs(co,eo,sl,0,bound,None)
        if r==-1:return list(path)
        bound=r
def ida_phase2(cp,ep,sp):
    def h(cp,ep,sp):
        return max(int(D_CP_SP[cp*24+sp]),int(D_EP_SP[ep*24+sp]))
    bound=h(cp,ep,sp);path=[]
    def dfs(cp,ep,sp,g,bound,prev_face):
        f=g+h(cp,ep,sp)
        if f>bound:return f
        if cp==0 and ep==0 and sp==0:return -1
        nxt=10**9
        for mi,mv in enumerate(P2MOVES):
            if mv[0]==prev_face:continue
            if prev_face and AXIS[mv[0]]==AXIS[prev_face] and mv[0]<prev_face:continue
            path.append(mv)
            r=dfs(int(CP_T[cp,mi]),int(EP_T[ep,mi]),int(SP_T[sp,mi]),g+1,bound,mv[0])
            if r==-1:return -1
            path.pop();nxt=min(nxt,r)
        return nxt
    while True:
        r=dfs(cp,ep,sp,0,bound,None)
        if r==-1:return list(path)
        bound=r
def solve_blind(mem_state):
    st=extract(mem_state)
    p1=ida_phase1(co_coord(st[1]),eo_coord(st[3]),slice_coord(st[2]))
    for mv in p1:st=apply_cubie(st,mv)
    cp=perm_rank(st[0]);ep=perm_rank(st[2][:8]);sp=perm_rank([x-8 for x in st[2][8:]])
    p2=ida_phase2(cp,ep,sp)
    return p1+p2
if __name__=='__main__':
    for trial in range(5):
        random.seed(1000+trial)
        scr=[random.choice(ALLMOVES) for _ in range(50)]
        mem=SOLVED
        for mv in scr:mem=apply_perm(mem,MOVES[mv])  # observe + memorize, then covered
        t0=time.time();sol=solve_blind(mem)
        out=mem
        for mv in sol:out=apply_perm(out,MOVES[mv])
        print(trial,'sol len',len(sol),'time',round(time.time()-t0,2),'solved',out==SOLVED)
