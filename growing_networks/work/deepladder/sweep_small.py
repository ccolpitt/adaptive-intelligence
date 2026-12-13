"""Shared product networks at the small sizes the separate product networks use (sizes below the first grid's 24). Appends to sweep_shared_<v>.jsonl."""
import json, os, sys, time
import dl, sweep_shared as SS
H = os.path.dirname(os.path.abspath(__file__))
for v in ("l2_01", "l2_0h", "l2_hh", "l2_11"):
    cfg = SS.V[v]; OUT = os.path.join(H, f"sweep_shared_{v}.jsonl"); done = {}
    if os.path.exists(OUT):
        for l in open(OUT):
            r = json.loads(l); done[(r["lr"], r["N"], r["seed"])] = r
    sizes = [12, 16, 20] if v != "l2_11" else [16, 24, 32, 48]
    for lr in (0.03, 0.1, 0.3):
        for N in sizes:
            for s in SS.SEEDS:
                k = (lr, N, s)
                if k not in done:
                    r = dl.fit_sequence(dl.ORDER, N, s, layers=cfg["layers"], pf=cfg["pf"], lr=lr)
                    r["variant"] = v; r["pf"] = list(cfg["pf"]); r["stages"] = [dict(task=x["task"], steps=x["steps"], work=x["work"]) for x in r["stages"]]
                    done[k] = r; open(OUT, "a").write(json.dumps(r) + "\n")
                    print(v, lr, N, s, r["ok"], "%.3g" % r["work"], time.strftime("%H:%M:%S"), flush=True)
                if not done[k]["ok"]: break
