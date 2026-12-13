"""Wider tuning of the adding-only one-layer shared network (task 4). Stage 1: size x rate. Stage 2 (around the best of stage 1):
test interval and number of lesson tasks. Tuning seeds 7100-7102. Rows -> sweep_shared_wide.jsonl (resumable)."""
import json, os, sys, time, statistics as st
import dl
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "sweep_shared_wide.jsonl")
SEEDS = [7100, 7101, 7102]
done = {}
if os.path.exists(OUT):
    for l in open(OUT):
        r = json.loads(l); done[(r["lr"], r["N"], r["test_every"], r["n_old"], r["seed"])] = r
def cfg_work(lr, N, te, no):
    ws = []
    for s in SEEDS:
        k = (lr, N, te, no, s)
        if k not in done:
            r = dl.fit_sequence(dl.ORDER, N, s, layers=1, pf=(0, 0), lr=lr, test_every=te, n_old=no)
            r["variant"] = "wide"; r["pf"] = [0, 0]; r["test_every"] = te; r["n_old"] = no
            r["stages"] = [dict(task=x["task"], steps=x["steps"], work=x["work"]) for x in r["stages"]]
            done[k] = r; open(OUT, "a").write(json.dumps(r) + "\n")
        if not done[k]["ok"]: return None
        ws.append(done[k]["work"])
    print("cfg", lr, N, te, no, "%.3g" % st.median(ws), time.strftime("%H:%M:%S"), flush=True)
    return st.median(ws)
best = None
for N in (80, 96, 112, 128):
    for lr in (0.04, 0.05, 0.07, 0.1):
        for no in (3, 4):
            w = cfg_work(lr, N, 10, no)
            if w and (best is None or w < best[0]): best = (w, lr, N, no)
print("stage3 best", best, flush=True)
