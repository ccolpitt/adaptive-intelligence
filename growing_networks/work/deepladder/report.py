"""Ratios from a final rows file. Usage: report.py <rows.jsonl> <sep_arm> <shared_arm> ... prints per-seed ratio, median, below-1 count."""
import json, sys, statistics as st
rows = [json.loads(l) for l in open(sys.argv[1])]
def sep_bill(arm):
    b = {}; ok = {}
    for r in rows:
        if r["arm"] == arm: b[r["seed"]] = b.get(r["seed"], 0) + r["work"]; ok[r["seed"]] = ok.get(r["seed"], True) and r["ok"]
    return b, ok
for sa in [a for a in sys.argv[2:] if a.startswith("sep")]:
    b, ok = sep_bill(sa); print(sa, "median bill %.3g" % st.median(b.values()), "all learned in", sum(ok.values()), "of", len(ok))
for sa in [a for a in sys.argv[2:] if a.startswith("sep")]:
    b, ok = sep_bill(sa)
    for a in [a for a in sys.argv[2:] if a.startswith("shared")]:
        R = []; n_ok = 0; W = []
        for r in rows:
            if r["arm"] == a and r["seed"] in b:
                R.append(r["work"] / b[r["seed"]]); n_ok += r["ok"]; W.append(r["work"])
        if R: print("%s / %s: shared median %.3g; ratio median %.2f (min %.2f max %.2f), below 1 on %d of %d, all right %d of %d" % (a, sa, st.median(W), st.median(R), min(R), max(R), sum(x < 1 for x in R), len(R), n_ok, len(R)))
