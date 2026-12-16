import json, sys, math, statistics
from pathlib import Path
HERE = Path("/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/exposures"); sys.path.insert(0, str(HERE))
import agg02, tasks30
rows = agg02.load(HERE / "results" / "ex03.jsonl")
S = agg02.table(rows, "showings"); E = agg02.table(rows, "exp"); F = agg02.table(rows, "flops")
arms = []
for r in rows:
    if r["arm"] not in arms: arms.append(r["arm"])
fin = lambda v: "inf" if not math.isfinite(v) else ("%.0f" % v if v >= 10 else "%.1f" % v)
print("median showings of each question by group; learned = tasks with >=6 of 10 starts learned")
for a in arms:
    out = []
    for g in ("easy", "middle", "hard"):
        ts = [t for t in tasks30.ALL if tasks30.GROUP[t] == g]
        out.append(fin(statistics.median([S[(a, t)]["median"] for t in ts])))
    lrn = sum(S[(a, t)]["learned"] >= 6 for t in tasks30.ALL)
    cm = [E[(a, t)]["median"] for t in tasks30.ALL]
    print("%-18s easy %5s middle %5s hard %5s  learned %2d/30  hidden-sum %d" % (a, *out, lrn, sum(S[(a, t)]["hidden"] for t in tasks30.ALL)))
res = {"arms": {}}
for a in arms:
    if a == "control": continue
    rat = []
    for t in tasks30.ALL:
        c, x = S[("control", t)]["median"], S[(a, t)]["median"]
        rat.append(None if not math.isfinite(x) or not math.isfinite(c) else x / c)
    res["arms"][a] = {"median_ratio_showings": rat}
res["arms"]["lm_hinge"]["median_showings_easy"] = [S[("lm_hinge", t)]["median"] for t in tasks30.EASY]
res["arms"]["lm_hinge"]["median_showings_middle"] = [S[("lm_hinge", t)]["median"] for t in tasks30.MIDDLE]
json.dump(res, open(HERE / "results" / "ex03.judge.json", "w"))
print("\nper task: control | lm_hinge | lm_hinge_small | lined | x2 | wrong0.1 | wrong0.3 | wrong_hinge | elm  (median showings; learned of 10 for control, lm_hinge)")
for t in tasks30.ALL:
    print("%-12s %-6s h=%2d N=%3d " % (t, tasks30.GROUP[t], S[("control", t)]["hidden"], rows[[r["task"] for r in rows].index(t)]["questions"]),
          " ".join("%7s" % fin(S[(a, t)]["median"]) for a in arms), " L:", S[("control", t)]["learned"], S[("lm_hinge", t)]["learned"])
