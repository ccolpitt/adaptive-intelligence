"""l009 (round five, step 6): what do the three big bracket tasks B2, B3, B4 have in common?
Climb (cross-entropy, every new task's answer nodes and new hidden nodes read all earlier nodes), 5 runs (seeds 200-204;
climb:all:all, deterministic, so the same networks as in l6_results.json except that small tasks may take up to 20000 steps). At the end, for each bracket task, a hidden node is
DEPENDED ON by the task when setting its output to zero makes at least one of the task's questions wrong (one node at a
time). Reports, per run, how many nodes B4 depends on, how many of those B3 also depends on, and how many of them B2 and B1
also depend on, and the same restricted to nodes built before B2 (the shared base).
Command: taskset -c 4 .venv/bin/python growing_networks/work/ladder/l6_overlap.py"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l6core
OUT = HERE / "l6_overlap.json"
res = json.loads(OUT.read_text()) if OUT.exists() else {}
for seed in range(200, 205):
    if str(seed) in res:
        continue
    net, rows = l6core.climb("binary", seed, loss="ce", head_policy="all", hid_policy="all", max_steps=20000)
    rof = np.array(net.rung_of_hidden)
    dep = {}
    for r in ("B1", "B2", "B3", "B4"):
        s, e = net.heads[r]
        read = np.where(net.alive & (net.Mho[:, s:e].sum(1) > 0))[0]
        a0 = net.rung_acc(r)
        dep[r] = set(int(h) for h in read if a0 - net.rung_acc(r, abl=[h]) > 1e-12)
    base = set(int(i) for i in np.where(~np.isin(rof, ["B2", "B3", "B4"]))[0])
    d4 = dep["B4"]
    res[str(seed)] = dict(hidden=int(net.H), by_rung={r: int((rof == r).sum()) for r in l6core.RUNGS}, dep_sizes={r: len(v) for r, v in dep.items()},
        b4=len(d4), b4_and_b3=len(d4 & dep["B3"]), b4_and_b2=len(d4 & dep["B2"]), b4_and_b3_and_b2=len(d4 & dep["B3"] & dep["B2"]),
        b4_and_b1=len(d4 & dep["B1"]), b4_in_base=len(d4 & base), b4_and_b3_in_base=len(d4 & dep["B3"] & base),
        b3=len(dep["B3"]), b3_and_b2=len(dep["B3"] & dep["B2"]), mastered=all(x["mastered"] for x in rows))
    OUT.write_text(json.dumps(res)); print(seed, res[str(seed)], flush=True)
print("median over runs:", {k: float(np.median([v[k] for v in res.values()])) for k in next(iter(res.values())) if isinstance(next(iter(res.values()))[k], (int, float))})
