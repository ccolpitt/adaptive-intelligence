"""Driver. Usage:
  exp.py run --out NAME --seeds 12300 12301 ... [--sets arith count grid bracket] [--ways ...]
Appends one json line per cell to results/NAME.jsonl (skips cells already there, so it can be resumed; it never rewrites a line).
"""
import sys, os, json, time, argparse
import cell

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("cmd")
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", type=int, nargs="+", required=True)
ap.add_argument("--sets", nargs="+", default=["arith", "count", "grid", "bracket"])
ap.add_argument("--ways", nargs="+", default=cell.WAYLIST)
a = ap.parse_args()
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
path = os.path.join(HERE, "results", a.out + ".jsonl")
done = set()
if os.path.exists(path):
    for l in open(path):
        r = json.loads(l); done.add((r["set"], r["way"], r["seed"]))
t0 = time.time()
for seed in a.seeds:
    for s in a.sets:
        for w in a.ways:
            if not cell.applicable(s, w) or (s, w, seed) in done: continue
            r = cell.run_cell(s, w, seed)
            with open(path, "a") as f: f.write(json.dumps(r, default=float) + "\n")
            print(f"{time.time() - t0:7.0f}s {s} {w} {seed} E_T={r['E_T']} breadth={r['breadth']:.2f} Mx={r['Mx']:.2f} D={r['D']:.2f}", flush=True)
