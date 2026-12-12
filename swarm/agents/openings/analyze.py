"""Collect exp-030 results. Run when the six runs have finished (or any time, for partial).

  cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/openings
  taskset -c 5-10 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python \
      /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/openings/analyze.py [--tactics]

Prints the no-search ladder score per cycle for each run and the arm means at
the last cycle all six share. With --tactics it also runs `tactics-by-geometry`
on each run's FINAL policy (the last trained network, not the champion) and
saves the numbers to results_tactics.json. The tactics step uses a search for
the in-distribution part, so it takes minutes per run; it runs six at once, one per core.
"""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

M = Path("/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/openings")
WT = Path("/local/home/cmcol/projects/adaptive-intelligence/.worktrees/openings")
PY = "/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python"
RUNS = [(a, s) for a in ("control", "openings") for s in (101, 102, 103)]

def cycles(arm, seed):
    d = M / "runs" / f"{arm}-s{seed}" / "store" / "cycles" / f"ri-{arm}-s{seed}"
    return [json.load(open(f)) for f in sorted(d.glob("*.json"))]

data = {r: cycles(*r) for r in RUNS}
n = min(len(v) for v in data.values())
print("cycles finished per run:", {f"{a}-{s}": len(v) for (a, s), v in data.items()})
print("\nladder score (no search) by cycle: rows = cycle")
print("cycle " + " ".join(f"{a[:3]}{s%100:>3}" for a, s in RUNS))
for i in range(max(len(v) for v in data.values())):
    print(f"{i:>5} " + " ".join(
        f"{data[r][i]['evaluation']['score']:6.3f}" if i < len(data[r]) else "     -" for r in RUNS))
if n:
    last = n - 1
    for arm in ("control", "openings"):
        sc = [data[(arm, s)][last]["evaluation"]["score"] for s in (101, 102, 103)]
        print(f"\n{arm}: cycle {last} scores {np.round(sc,3)} mean {np.mean(sc):.3f} sd {np.std(sc, ddof=1):.3f}")
    c = np.mean([data[("control", s)][last]["evaluation"]["score"] for s in (101, 102, 103)])
    o = np.mean([data[("openings", s)][last]["evaluation"]["score"] for s in (101, 102, 103)])
    print(f"difference (openings - control) at cycle {last}: {o-c:+.3f}   (prediction needs >= +0.06; seed spread ~0.06)")
    print("\nsanity contradictions per run:",
          {f"{a}-{s}": sum(1 for rec in v for f in (rec.get('sanity') or []) if f.get('severity') == 'contradiction') for (a, s), v in data.items()})

if "--tactics" in sys.argv:
    import os
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    def tac(item):
        i, (arm, seed) = item
        store = M / "runs" / f"{arm}-s{seed}" / "store"
        pid = data[(arm, seed)][-1]["challenger_id"]
        out = subprocess.run(["taskset", "-c", str(5 + i), PY, "-m", "harness", "tactics-by-geometry",
                              "--store", str(store), "--policy", pid, "--json"],
                             cwd=WT, env=env, capture_output=True, text=True)
        return f"{arm}-s{seed}", pid, (json.loads(out.stdout) if out.returncode == 0 else out.stderr[-500:])
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(tac, enumerate(RUNS)))
    json.dump(res, open(M / "results_tactics.json", "w"), indent=1)
    print("\nsaved", M / "results_tactics.json", "- compare take-win / block rates, off-distribution vs in-distribution, per arm")
