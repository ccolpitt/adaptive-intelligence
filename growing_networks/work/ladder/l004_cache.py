"""l004: how much of the climb's work is frozen earlier nodes being recomputed on the same questions at every step?
Re-runs the 10 flat climbs of l001 (binary, seeds 200-209; deterministic, so work B must equal l001's: checked) and
reports work B (only the asked task's path), B-cached (frozen earlier nodes computed once per task, then kept) and
C-cached (the same, with earlier nodes the task does not depend on switched off), against the 16-alone arm of l001.
Command: taskset -c 3 .venv/bin/python growing_networks/work/ladder/l004_cache.py"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lcore
from lcore import RUNGS
l1 = json.loads((HERE / "l001_partial.json").read_text())
OUT = HERE / "l004_partial.json"
done = json.loads(OUT.read_text()) if OUT.exists() else {}
for s in range(200, 210):
    if str(s) in done:
        continue
    _, rows = lcore.climb("binary", s)
    ref = l1[f"flat_climb|binary|{s}"]["rows"]
    same = all(abs(a["work"]["B"] - b["work"]["B"]) < 1e-6 * max(1, b["work"]["B"]) for a, b in zip(rows, ref))
    done[str(s)] = dict(per_rung={r["rung"]: {k: r["work"][k] for k in ("old", "A", "B", "C", "Bc", "Cc")} for r in rows}, reproduces_l001=same)
    OUT.write_text(json.dumps(done)); print(s, same, flush=True)
alone = {m: [sum(r["work"]["B"] for r in l1[f"flat_scratch|binary|{s}"]["rows"]) for s in range(200, 210)] for m in ("B",)}
print("\nmedian ratio climb/alone (alone arm uses B, which equals its cached value because nothing earlier exists):")
for m in ("old", "A", "B", "C", "Bc", "Cc"):
    if m == "old":
        al = [sum(r["work_old"] for r in l1[f"flat_scratch|binary|{s}"]["rows"]) for s in range(200, 210)]
    elif m == "A":
        al = [sum(r["work"]["A"] for r in l1[f"flat_scratch|binary|{s}"]["rows"]) for s in range(200, 210)]
    else:
        al = alone["B"]
    cl = [sum(v[m] for v in done[str(s)]["per_rung"].values()) for s in range(200, 210)]
    rr = [a / b for a, b in zip(cl, al)]
    print(m, round(float(np.median(rr)), 2), round(float(np.percentile(rr, 5)), 2), round(float(np.percentile(rr, 95)), 2))
print("cumulative ratio by task (Bc):")
for i, t in enumerate(RUNGS):
    rr = []
    for s in range(200, 210):
        c = sum(done[str(s)]["per_rung"][RUNGS[j]]["Bc"] for j in range(i + 1))
        a = sum(r["work"]["B"] for r in l1[f"flat_scratch|binary|{s}"]["rows"][:i + 1])
        rr.append(c / a)
    print(t, round(float(np.median(rr)), 2))
