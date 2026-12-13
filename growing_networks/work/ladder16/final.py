"""l16-001..003 on seeds 8000-8009. Usage: final.py [arm,...]  (resumable; rows in final_rows.jsonl)
arms: sep_tuned, sep_fixed, shared, one_layer, every, random, smaller_half"""
import json, os, sys, time
import l16, pick, sweep_shared as SS
H = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(H, "final_rows.jsonl")
SEEDS = list(range(8000, 8010))
done = {}
if os.path.exists(OUT):
    for l in open(OUT):
        r = json.loads(l); done[(r["arm"], r.get("task"), r["seed"])] = r
def save(r):
    done[(r["arm"], r.get("task"), r["seed"])] = r; open(OUT, "a").write(json.dumps(r) + "\n")
def run_sep(arm, cfgs):
    for s in SEEDS:
        for t in l16.ORDER:
            if (arm, t, s) in done: continue
            c = cfgs[t]
            r = l16.fit_alone(t, c["N"], s, layers=c["layers"], lr=c["lr"], pf=c.get("pf", 0.0)); r["arm"] = arm; save(r)
def run_shared(arm, variant, N=None):
    b = pick.best_shared(variant); c = dict(b[1])
    if N: c["N"] = N
    for s in SEEDS:
        if (arm, None, s) in done: continue
        r = l16.fit_sequence(SS.get_order(SS.VARIANTS[variant]["order"], s), c["N"], s, layers=c["layers"], pf=SS.VARIANTS[variant]["pf"],
                             lr=c["lr"], lessons=SS.VARIANTS[variant]["lessons"], share_head=SS.VARIANTS[variant].get("share_head", True))
        r["arm"] = arm; r["cfg"] = c; r["stages"] = [dict(task=x["task"], steps=x["steps"], new=x["new"], old=x["old"], test=x["test"], work=x["work"]) for x in r["stages"]]
        save(r); print(arm, s, r["ok"], "%.3g" % r["work"], time.strftime("%H:%M:%S"), flush=True)
if __name__ == "__main__":
    arms = sys.argv[1].split(",") if len(sys.argv) > 1 else ["sep_tuned", "sep_fixed", "shared", "shared_2layer", "every", "random", "smaller_half", "privhead"]
    for a in arms:
        if a == "sep_tuned":
            run_sep(a, {t: v[1] for t, v in pick.best_sep().items()})
        elif a == "sep_fixed":
            run_sep(a, {t: dict(N=40, layers=1, lr=0.03) for t in l16.ORDER})
        elif a == "shared_2layer": run_shared(a, "main")
        elif a == "shared": run_shared(a, "layer1")
        elif a == "one_layer": run_shared(a, "layer1")
        elif a == "privhead": run_shared(a, "privhead")
        elif a == "every": run_shared(a, "every")
        elif a == "random": run_shared(a, "random")
        elif a == "smaller_half": run_shared(a, "layer1", N=pick.best_shared("layer1")[1]["N"] // 2)
        print("arm done", a, time.strftime("%H:%M:%S"), flush=True)
