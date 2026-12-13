"""Tuning of the shared side. Usage: sweep_shared.py <variant> ; variants defined in VARIANTS.
Tuning seeds 7100-7102. Rows to sweep_shared_<variant>.jsonl (resumable)."""
import json, os, sys, time
import l16
VARIANTS = {
 "main":   dict(layers=(2,), pf=0.0, lessons="lazy", order="easy"),
 "layer1": dict(layers=(1,), pf=0.0, lessons="lazy", order="easy"),
 "every":  dict(layers=(1,), pf=0.0, lessons="every", order="easy"),
 "allold": dict(layers=(1,), pf=0.0, lessons="all", order="easy"),
 "privhead": dict(layers=(1,), pf=0.0, lessons="lazy", order="easy", share_head=False),
 "random": dict(layers=(1,), pf=0.0, lessons="lazy", order="random"),
 "prod50": dict(layers=(1,), pf=0.5, lessons="lazy", order="easy"),
 "prod100": dict(layers=(1,), pf=1.0, lessons="lazy", order="easy"),
}
SIZES = [24, 32, 48, 64, 96, 128]
LRS = (0.01, 0.03, 0.1, 0.3)
SEEDS = [7100, 7101, 7102]
def get_order(kind, seed):
    if kind == "easy": return list(l16.ORDER)
    import random
    o = list(l16.ORDER); random.Random(seed).shuffle(o); return o
if __name__ == "__main__":
    v = sys.argv[1]; cfg = VARIANTS[v]
    OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"sweep_shared_{v}.jsonl")
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            r = json.loads(l); done.add((r["layers"], r["lr"], r["N"], r["seed"]))
    for L in cfg["layers"]:
        for lr in (LRS if cfg["pf"] == 0 else LRS[1:]):
            for N in SIZES:
                for s in SEEDS:
                    if (L, lr, N, s) in done: continue
                    r = l16.fit_sequence(get_order(cfg["order"], s), N, s, layers=L, pf=cfg["pf"], lr=lr, lessons=cfg["lessons"], share_head=cfg.get("share_head", True))
                    r["variant"] = v; r["stages"] = [dict(task=x["task"], steps=x["steps"], work=x["work"]) for x in r["stages"]]
                    open(OUT, "a").write(json.dumps(r) + "\n")
                    print(v, L, lr, N, s, r["ok"], "%.3g" % r["work"], r["steps"], time.strftime("%H:%M:%S"), flush=True)
