import json, sys, math, statistics
from pathlib import Path
HERE = Path("/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/exposures"); sys.path.insert(0, str(HERE))
import agg02, tasks30
H = json.load(open(HERE.parent / "taskbank" / "measure_results.json"))
e1 = json.load(open(HERE / "results" / "ex01.json"))
rows = agg02.load(HERE / "results" / "ex03.jsonl")
if (HERE / "results" / "ex03b.jsonl").exists():
    b = agg02.load(HERE / "results" / "ex03b.jsonl")
    fixed = {r["arm"] for r in b}
    rows = [r for r in rows if r["arm"] not in fixed] + b
S = agg02.table(rows, "showings"); E = agg02.table(rows, "exp"); F = agg02.table(rows, "flops")
fmt = lambda v: "none" if not math.isfinite(v) else ("%.0f" % v if v >= 10 else "%.1f" % v)
fmtE = lambda v: "none" if not math.isfinite(v) else "{:,.0f}".format(v)
arms = sorted({a for a, _ in S})
out = ["| Task | Group | Questions | Hidden neurons | Showings of each question today (bank record) | Showings, my rerun of today's learner, 5 starts | Showings, Adam control 10 fresh starts | Best median showings found (arm that reached it, hidden neurons) | Total exposures at the best | Levenberg-Marquardt + hinge: showings | Levenberg-Marquardt + hinge: total exposures | Levenberg-Marquardt + hinge: learned on (of 10 starts) |",
       "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for t in tasks30.ALL:
    N = S[("control", t)] and rows[[r["task"] for r in rows].index(t)]["questions"]
    best = None
    for a in arms:
        if a.startswith('elm'): continue
        x = S[(a, t)]
        if x["learned"] >= 6 and (best is None or x["median"] < S[(best, t)]["median"]):
            best = a
    h = S[("control", t)]["hidden"]
    bh = S[(best, t)]["hidden"] if best else h
    out.append("| %s | %s | %d | %d | %s | %s | %s | %s (%s, %d) | %s | %s | %s | %d |" % (
        t, tasks30.GROUP[t], N, h, fmt(H[t]["median_steps"]), fmt(e1[t]["median_steps"] or math.inf), fmt(S[("control", t)]["median"]),
        fmt(S[(best, t)]["median"]) if best else "none", best, bh, fmtE(E[(best, t)]["median"]) if best else "-",
        fmt(S[("lm_hinge", t)]["median"]), fmtE(E[("lm_hinge", t)]["median"]), S[("lm_hinge", t)]["learned"]))
open(HERE / "results" / "table30.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
# group totals: median showings and compute
for g in ("easy", "middle", "hard"):
    ts = [t for t in tasks30.ALL if tasks30.GROUP[t] == g]
    for a in ("control", "lm_hinge", "adam_wrong_lr0.1"):
        print(g, a, "median showings", fmt(statistics.median([S[(a, t)]["median"] for t in ts])), "median flops %.2e" % statistics.median([F[(a, t)]["median"] for t in ts]))
