"""Descriptive (not registered): from the sq001 result file, for each seed the smallest size at which that seed's network fitted the training
questions, against the same seed at the first grid size at least 3 times larger. Prints, per task and method: share of seeds with the
smaller network better / equal / worse and the mean difference in held-back accuracy. Read only."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
res = json.load(open(os.path.join(HERE, "results", "sq001_results.json")))
for task in ("sumdiff", "compare", "calc", "pointer"):
    for m in ("plain", "wd"):
        sizes = sorted({int(k.split("|")[1].split("_h")[1]) for k in res if k.startswith(task + "|") and f"add_{m}_" in k})
        seeds = sorted({int(k.split("|")[2]) for k in res if k.startswith(task + "|")})
        better = equal = worse = 0; diffs = []; small_sizes = []
        for s in seeds:
            fit = [h for h in sizes if res[f"{task}|add_{m}_h{h}|{s}"]["fit"]]
            if not fit: continue
            h0 = fit[0]
            big = [h for h in fit if h >= 3 * h0]
            if not big: continue
            h1 = big[0]
            a, b = res[f"{task}|add_{m}_h{h0}|{s}"]["held"], res[f"{task}|add_{m}_h{h1}|{s}"]["held"]
            diffs.append(a - b); small_sizes.append((h0, h1))
            better += a > b + 1e-9; worse += a < b - 1e-9; equal += abs(a - b) <= 1e-9
        n = better + equal + worse
        print(f"{task:8s} {m:5s} seeds compared {n:2d}: smaller better {better}, equal {equal}, worse {worse}; mean held-back difference {np.mean(diffs) if diffs else float('nan'):+.3f}; size pairs {sorted(set(small_sizes))}")
