import json, sys, statistics
from pathlib import Path
HERE = Path("/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/exposures")
rows = [json.loads(l) for l in open(HERE / "results" / "ex05.jsonl")]
methods = sorted({r["method"] for r in rows})
tasks = []
for r in rows:
    if r["task"] not in tasks:
        tasks.append(r["task"])
fr = sorted({r["frac"] for r in rows})
need = {}
for m in methods:
    print("\n== method", m, ": cell = median held-back accuracy over 10 starts (share of held-back questions with every answer node right); in brackets, starts of 10 that got every question right")
    print("%-12s %5s %6s | " % ("task", "N", "common") + " ".join("%11s" % ("shown %.0f%%" % (100 * f)) for f in fr) + " | smallest share with >=8/10 all-right")
    for t in tasks:
        rs = [r for r in rows if r["method"] == m and r["task"] == t]
        if not rs:
            continue
        cells, ok_frac = [], None
        for f in fr:
            c = [r for r in rs if r["frac"] == f]
            g = statistics.median([r["held_right"] for r in c]); k = sum(r["everything_right"] for r in c)
            cells.append("%.2f (%2d)" % (g, k))
            if ok_frac is None and k >= 8:
                ok_frac = f
        com = statistics.median([r["common_share"] for r in rs])
        need[(m, t)] = ok_frac
        print("%-12s %5d %6.2f | " % (t, rs[0]["questions"], com) + " ".join("%11s" % c for c in cells) + " | %s" % (ok_frac if ok_frac else ">0.9 (none)"))
json.dump({"%s|%s" % k: v for k, v in need.items()}, open(HERE / "results" / "ex05.need.json", "w"))
