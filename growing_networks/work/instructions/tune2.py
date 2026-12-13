"""tuning only (seeds 100-103): does training past the first perfect step, or a weight penalty, raise zero-shot accuracy?"""
import sys, statistics as st
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import inst
tasks = inst.logic_family(inst.BASES3, 3, False, 7)
for arm,k in (("direct",8),("keymlp",16),("key",16),("input",8)):
  for ms,wd in ((0,0),(100,0),(300,0),(1000,0),(300,1e-3),(300,1e-2)):
    rs=[]
    for s in range(100,104):
        ho,tr=inst.split(tasks,6,s); r,*_=inst.run_zero_shot(arm,tr,ho,s,k=k,min_steps=ms,wd=wd); rs.append(r)
    print(arm,k,"min_steps",ms,"wd",wd,"acc",round(st.mean(r["heldout_acc"] for r in rs),3),"exact",st.mean(r["heldout_exact"] for r in rs),flush=True)
