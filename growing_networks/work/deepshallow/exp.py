"""Driver: exp.py --out NAME --seeds ... [--targets ...] [--rules ...]. Appends one json line per run to results/NAME.jsonl (resumable, never rewrites)."""
import sys, os, json, time, argparse
import dp
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, nargs="+", required=True)
ap.add_argument("--targets", nargs="+", default=["add3", "add4", "sub3", "count6", "lit_less", "B2"])
ap.add_argument("--rules", nargs="+", default=[r for r in dp.RULES if r not in ("r18_grown_wd003_anchor", "r19_fixed_wd01_anchor", "r28_grown_wd003_anchor10")])
a = ap.parse_args()
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
path = os.path.join(HERE, "results", a.out + ".jsonl")
done = set()
if os.path.exists(path):
    for l in open(path):
        r = json.loads(l); done.add((r["rule"], r["target"], r["seed"]))
t0 = time.time()
for seed in a.seeds:
    for t in a.targets:
        for rule in a.rules:
            if (rule, t, seed) in done: continue
            r = dp.run(rule, t, seed)
            with open(path, "a") as f: f.write(json.dumps(r, default=float) + "\n")
            print(f"{time.time()-t0:7.0f}s {rule} {t} {seed} {r['kind']}", flush=True)
