import sys,time
sys.path.insert(0,"/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/unrelated")
from ul import *
for fam,n in [("c_ops",16),("a_chain",8),("a_brackets",4),("d_skills",4)]:
    ts=family(fam,n)
    for t in ts[:16:5]+[ts[-1]]:
        t0=time.time(); r=alone(t,32,0,lr=0.1,max_steps=1000); print(fam,t["name"],t["x"].shape,r["ok"],r["steps"],f"{r['compute']:.2e}",f"{time.time()-t0:.1f}s",flush=True)
