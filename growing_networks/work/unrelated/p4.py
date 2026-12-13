import sys
sys.path.insert(0,"../milestone")
import ms
from ul import *
ts=family("a_brackets",4)
for s in (200,201):
    a=ms.teach_sequence(ms.NAMES,44,s,lazy=True)
    b=teach_sequence(ts,44,s,lr=0.03)
    print(s,"ms",f"{a['compute']:.2e}",[x['steps'] for x in a['stages']],a['all_ok'],"mine",f"{b['compute']:.2e}",[x['steps'] for x in b['stages']],b['all_ok'],flush=True)
    sep=[alone(t,n,s,lr=0.03) for t,n in zip(ts,(12,44,56,64))]
    print(" sep",f"{sum(r['compute'] for r in sep):.2e}",[r['steps'] for r in sep])
