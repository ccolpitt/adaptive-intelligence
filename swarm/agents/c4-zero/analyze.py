"""Progress of the c4-zero runs against games and hours, and against the three
plain-self-play control runs of exp-030 (same recipe, one game at a time).

usage: python swarm/agents/c4-zero/analyze.py     (reads files only; cheap)
Columns: cycle, games, then ladder score (one look, no search) per run, and
minutes per cycle for the two live runs. Last lines: hours so far and the first
cycle at which each run reached 0.40, 0.50, 0.60 and 0.70.
"""
import json
from pathlib import Path
import numpy as np

R = Path("/local/home/cmcol/projects/adaptive-intelligence/swarm/agents")


def load(path):
    return [json.load(open(f)) for f in sorted(Path(path).glob("*.json"))] if Path(path).exists() else []


runs = {
    "main": load(R / "c4-zero/runs/main/store/cycles/c4zero-main"),
    "par": load(R / "c4-zero/runs/par/store/cycles/c4zero-par"),
    "head": load(R / "c4-zero/runs/head/store/cycles/c4zero-head"),
}
for s in (101, 102, 103):
    runs[f"ctl{s % 100}"] = load(R / f"openings/runs/control-s{s}/store/cycles/ri-control-s{s}")
names = list(runs)
print("cycle games " + " ".join(f"{n:>6}" for n in names) + "   min/cycle par head")
for i in range(max(len(v) for v in runs.values())):
    cells = [f"{runs[n][i]['evaluation']['score']:6.3f}" if i < len(runs[n]) else "     -" for n in names]
    mins = [f"{runs[n][i]['wall_seconds'] / 60:5.1f}" if i < len(runs[n]) else "    -" for n in ("par", "head")]
    print(f"{i:>5} {200 * (i + 1):>5} " + " ".join(cells) + "   " + " ".join(mins))
print()
for n in ("main", "par", "head"):
    v = runs[n]
    if not v:
        continue
    hrs = sum(r["wall_seconds"] for r in v) / 3600
    sc = [r["evaluation"]["score"] for r in v]
    hits = {t: next((i + 1 for i, x in enumerate(sc) if x >= t), None) for t in (0.4, 0.5, 0.6, 0.7)}
    print(f"{n}: {len(v)} cycles, {200 * len(v)} games, {hrs:.2f} h of cycle time, best {max(sc):.3f}, "
          f"last-3 mean {np.mean(sc[-3:]):.3f}; first cycle count reaching 0.4/0.5/0.6/0.7: {hits}")
ctl = [runs[f"ctl{s}"] for s in (1, 2, 3)]
k = min(len(c) for c in ctl)
if runs["par"] and k:
    m = min(k, len(runs["par"]))
    c = np.mean([[r["evaluation"]["score"] for r in x[:m]] for x in ctl], axis=0)
    p = [r["evaluation"]["score"] for r in runs["par"][:m]]
    print(f"\npar minus control mean over the first {m} cycles: {np.mean(np.array(p) - c):+.3f} "
          f"(last 5: {np.mean((np.array(p) - c)[-5:]):+.3f}); control seed sd about 0.03-0.06")
if runs["par"] and runs["head"]:
    m = min(len(runs["par"]), len(runs["head"]))
    d = np.array([r["evaluation"]["score"] for r in runs["head"][:m]]) - np.array([r["evaluation"]["score"] for r in runs["par"][:m]])
    print(f"head minus par over the first {m} cycles: {d.mean():+.3f} (last 5: {d[-5:].mean():+.3f}); bar for exp-036 is +0.09 at cycles 18-22")
