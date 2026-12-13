"""l16-004: product neurons on both sides, seeds 8000-8009. Rows in final_prod_rows.jsonl (resumable).
Needs sweep_sep_pf0.5.jsonl / pf1.0 and sweep_shared_prod50 / prod100 first."""
import json, os, sys, time
import l16, pick, sweep_shared as SS
H = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(H, "final_prod_rows.jsonl")
SEEDS = list(range(8000, 8010))
done = {}
if os.path.exists(OUT):
    for l in open(OUT):
        r = json.loads(l); done[(r["arm"], r.get("task"), r["seed"])] = r
def save(r):
    done[(r["arm"], r.get("task"), r["seed"])] = r; open(OUT, "a").write(json.dumps(r) + "\n")
for arm, pf, sepf, var in [("prod50", 0.5, "sweep_sep_pf0.5.jsonl", "prod50"), ("prod100", 1.0, "sweep_sep_pf1.0.jsonl", "prod100")]:
    cfgs = {t: v[1] for t, v in pick.best_sep(sepf).items()}
    bs = pick.best_shared(var)
    for s in SEEDS:
        for t in l16.ORDER:
            if ("sep_" + arm, t, s) in done: continue
            c = cfgs[t]; r = l16.fit_alone(t, c["N"], s, layers=c["layers"], lr=c["lr"], pf=pf); r["arm"] = "sep_" + arm; save(r)
        if (arm, None, s) in done: continue
        c = bs[1]
        r = l16.fit_sequence(l16.ORDER, c["N"], s, layers=c["layers"], pf=pf, lr=c["lr"], lessons="lazy")
        r["arm"] = arm; r["cfg"] = c; r["stages"] = [dict(task=x["task"], steps=x["steps"], new=x["new"], old=x["old"], test=x["test"], work=x["work"]) for x in r["stages"]]
        save(r); print(arm, s, r["ok"], "%.3g" % r["work"], time.strftime("%H:%M:%S"), flush=True)
