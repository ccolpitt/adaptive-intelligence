import numpy as np
from share4 import *
for t in SINGLES:
    for rs in (24,96):
        rr=[learn_single(t,s,rs) for s in range(5)]
        print(t.name,rs,"mastered",sum(r['mastered'] for r in rr),"/5 steps",[r['steps'] for r in rr],"hidden",[r['hidden'] for r in rr],flush=True)
