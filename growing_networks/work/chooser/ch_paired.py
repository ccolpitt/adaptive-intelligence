"""Paired comparisons (same seed = same starting network) and stall analysis.
Usage: ch_paired.py   (reads ch001.json, ch002.json, ch003.json)"""
import json, statistics as st, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent


def load(n):
    p = HERE / f"{n}.json"
    return json.loads(p.read_text()) if p.exists() else {}


R1 = load("ch001")
W = {}
for k, r in R1.items():
    W.setdefault(r["chooser"], {})[r["seed"]] = r["work"]
print("ch001 paired work ratio (row / column) median, and runs where row < column, out of 10")
cs = [c for c in ["lp", "lprel", "randu", "loss", "fixed", "random", "all", "rev"] if c in W]
print("        " + " ".join(f"{c:>12}" for c in cs))
for a in cs:
    row = []
    for b in cs:
        sd = sorted(set(W[a]) & set(W[b]))
        ra = [W[a][s] / W[b][s] for s in sd]
        row.append(f"{st.median(ra):5.2f} ({sum(x < 1 for x in ra):2d}/{len(sd)})")
    print(f"{a:8}" + " ".join(f"{x:>12}" for x in row))

# the work split: time spent on the three big bracket tasks and tests
print("\nch001 share of visits on each task (median over runs), lp vs fixed")
for c in ("lp", "fixed", "randu"):
    rs = [r for r in R1.values() if r["chooser"] == c]
    print(c, {t: int(st.median(r["visits"][t] for r in rs)) for t in rs[0]["visits"]})

BIG = {"calc", "B1", "B2", "B3", "B4"}
for n in ("ch002", "ch003"):
    R = load(n)
    if not R:
        continue
    print(f"\n{n}: stall events")
    by = {}
    for r in R.values():
        by.setdefault(r["chooser"], []).append(r)
    for c, rs in by.items():
        first = Counter(r["stalls"][0]["task"] for r in rs if r["stalls"])
        allst = Counter(s["task"] for r in rs for s in r["stalls"])
        unl = Counter(t for r in rs for t in r["unlearned"])
        print(f"{c:7} solved {sum(r['solved'] for r in rs)}/10  H_end med {st.median(r['H_end'] for r in rs):.0f}  first-stall step med "
              f"{st.median(r['stalls'][0]['step'] for r in rs if r['stalls']) if any(r['stalls'] for r in rs) else None}  first {dict(first)}")
        print(f"        all stalls (first 12 per run) by task {dict(allst)}  unlearned at end {dict(unl)}")
        # does the first stall fall on a task unlearned at the end (fixed size) ?
        if n == "ch002":
            hit = [r["stalls"][0]["task"] in r["unlearned"] for r in rs if r["stalls"]]
            print(f"        first stall on a task still unlearned at the cap: {sum(hit)}/{len(hit)}")
