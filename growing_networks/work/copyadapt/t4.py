import sys, time
from ccopy import *
tasks = fam("nested", 4)
hp = dict(HPC)
def build(upto, seed=100):
    st = State()
    for i,t in enumerate(tasks[:upto]):
        att, ok = fresh_stage(st, t, seed*1000+i, hp); att.commit(); print("fresh", t["name"], att.steps, ok, att.n)
    return st
st = build(2)
t = tasks[2]
for lr, n0, win, warm in [(0.03,16,1,True),(0.1,16,1,True),(0.01,16,1,True),(0.03,8,1,True),(0.03,16,1,False),(0.03,4,1,True),(0.03,16,2,True)]:
    h = dict(hp, lr=lr, n0=n0, window=win)
    s2 = State(); s2.blocks = list(st.blocks); s2.tasks = dict(st.tasks)
    att = Cpy(s2, t, sel_all(s2), n0, 7, h)
    if warm:
        src, _ = pick_related(s2, t, att.outs, att.q); att.warm_head(src)
        with torch.no_grad(): d = (att.out()[:, [list(t['ycols'].tolist()).index(g) for g in tasks[1]['ycols'].tolist() if g in t['ycols'].tolist()]] - answer_task(s2, dict(tasks[1], x=t['x']))[:, [i for i,g in enumerate(tasks[1]['ycols'].tolist()) if g in t['ycols'].tolist()]]).abs().max().item() if n0 == 0 else -1
        print("warm src", src, "exact diff", d, "loss0", att.loss())
    else: print("loss0", att.loss())
    L=[]
    t0=time.time(); ok = att.run(1500); print(lr, n0, win, warm, "ok", ok, "steps", att.steps, "n", att.n, f"work {att.work:.2e}", round(time.time()-t0,1), flush=True)
