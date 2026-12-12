import sys,time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from curriculum import *
task,rep,x,y=bracket_data()
for mode in ("frozen","tuned","structure_only"):
  for h_in,h_c in ((8,16),(8,32)):
    for s in (100,101):
        t=time.time(); r=run_mode(mode,h_in,h_c,s,steps=6000)
        extra=""
        if r["share"] is not None:
            c=fold_to_core(r["net"]); extra=f" core {evaluator.score(c,task,rep)['correct']}/486 hidden {c.n_hidden}"
        print(mode,h_in,h_c,s,{k:v for k,v in r.items() if k!='net'},extra,round(time.time()-t),"s",flush=True)
