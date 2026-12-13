"""deepladder tuning of the shared side. Usage: sweep_shared.py <variant>. Tuning seeds 7100-7102; rows -> sweep_shared_<v>.jsonl.
A config is abandoned after its first failing seed. Variants: layers, pf=(layer1 share, layer2 share), lessons knobs."""
import json, os, sys, time
import dl
H = os.path.dirname(os.path.abspath(__file__))
V = {
 "l1":     dict(layers=1, pf=(0, 0)),
 "l2_00":  dict(layers=2, pf=(0, 0)),
 "l2_0h":  dict(layers=2, pf=(0, 0.5)),
 "l2_01":  dict(layers=2, pf=(0, 1.0)),
 "l2_hh":  dict(layers=2, pf=(0.5, 0.5)),
 "l2_11":  dict(layers=2, pf=(1.0, 1.0)),
 "l1_h":   dict(layers=1, pf=(0.5, 0)),
 "wide":   dict(layers=1, pf=(0, 0)),
}
SIZES = [24, 32, 48, 64, 96]
LRS = (0.01, 0.03, 0.1, 0.3)
SEEDS = [7100, 7101, 7102]
if __name__ == "__main__":
    v = sys.argv[1]; cfg = V[v]; OUT = os.path.join(H, f"sweep_shared_{v}.jsonl")
    done = {}
    if os.path.exists(OUT):
        for l in open(OUT):
            r = json.loads(l); done[(r["lr"], r["N"], r["seed"])] = r
    for lr in LRS:
        for N in SIZES:
            for s in SEEDS:
                k = (lr, N, s)
                if k not in done:
                    r = dl.fit_sequence(dl.ORDER, N, s, layers=cfg["layers"], pf=cfg["pf"], lr=lr)
                    r["variant"] = v; r["pf"] = list(cfg["pf"]); r["stages"] = [dict(task=x["task"], steps=x["steps"], work=x["work"]) for x in r["stages"]]
                    done[k] = r; open(OUT, "a").write(json.dumps(r) + "\n")
                    print(v, lr, N, s, r["ok"], "%.3g" % r["work"], time.strftime("%H:%M:%S"), flush=True)
                if not done[k]["ok"]: break
