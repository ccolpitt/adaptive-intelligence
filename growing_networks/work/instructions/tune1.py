"""tuning only (seeds 100-103): key arms, vector size k, hard or soft gate."""
import sys, statistics as st
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import inst
tasks = inst.logic_family(inst.BASES3, 3, False, 7)
cfgs = [("direct",8,False),("direct",8,True)]+[(a,k,h) for a in ("key","keymlp") for k in (2,4,8,16) for h in (False,True)]
for arm,k,hard in cfgs:
    rs=[]
    for s in range(100,104):
        ho,tr=inst.split(tasks,6,s); r,*_=inst.run_zero_shot(arm,tr,ho,s,k=k,hard_gate=hard); rs.append(r)
    print(arm,k,hard,"train_learned",st.mean(r["train_learned"] for r in rs),"acc",round(st.mean(r["heldout_acc"] for r in rs),3),"exact",st.mean(r["heldout_exact"] for r in rs),"steps",st.mean(r["steps"] for r in rs),flush=True)
