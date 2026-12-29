import random,time
from heuristic import solve_blind,apply_perm,MOVES,ALLMOVES,SOLVED
from perception import render,recognize
conds=[('normal',{}),('bright+30',{'brightness':1.3}),('bright-30',{'brightness':0.7}),
       ('gain',{'gain':(1.2,0.9,0.8)}),('noise15',{'noise':15}),('all',{'brightness':0.8,'gain':(1.15,0.95,0.85),'noise':10})]
for name,kw in conds:
    ok=0;N=20
    for t in range(N):
        random.seed(2000+t)
        scr=[random.choice(ALLMOVES) for _ in range(50)]
        state=SOLVED
        for mv in scr:state=apply_perm(state,MOVES[mv])
        rec=recognize(render(state,seed=t,**kw))
        ok+=rec==state
    print(name,ok,'/',N)
# end to end 20
ok=0;lens=[];times=[]
for t in range(20):
    random.seed(3000+t)
    scr=[random.choice(ALLMOVES) for _ in range(50)]
    state=SOLVED
    for mv in scr:state=apply_perm(state,MOVES[mv])
    rec=recognize(render(state,brightness=0.85,gain=(1.1,0.95,0.9),noise=8,seed=t))
    if rec!=state:continue
    t0=time.time();sol=solve_blind(rec);times.append(time.time()-t0);lens.append(len(sol))
    out=state
    for mv in sol:out=apply_perm(out,MOVES[mv])  # actuator sim: apply compiled moves
    ok+=out==SOLVED
print('end2end',ok,'/20 avg_len',sum(lens)/len(lens),'avg_time',round(sum(times)/len(times),2))
