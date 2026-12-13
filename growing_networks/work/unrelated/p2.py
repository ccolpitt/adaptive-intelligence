from ul import *
ts=family("c_ops",4)
for t in ts[:2]:
    for N in (16,24,32):
        for lr in (0.1,0.2,0.3):
            rs=[alone(t,N,s,lr=lr,max_steps=2500) for s in (100,101,102,103)]
            print(t["name"],N,lr,sum(r["ok"] for r in rs),f"{np.median([r['compute'] for r in rs]):.2e}",flush=True)
