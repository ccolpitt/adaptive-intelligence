"""Mastery test (20261216): champion vs the perfect-play program looking DEPTH moves ahead.

usage: mastery.py DEPTH THINK OUT.json [GROUP]
  DEPTH  solver depth in plies (6 or 8)
  THINK  0 = champion looks once (no thinking ahead); N>0 = budget of N positions per move
  GROUP  standard | fresh | both (default both)
Every (opening, seat) is one game (all play is deterministic). Win 1, draw 0.5, loss 0.
Run from the main repository root (it needs store/ and harness/)."""
import json, sys, time
import numpy as np, torch
sys.path.insert(0, ".")
from harness.improvement_loop import Store
from harness.tasks.connect4_ladder import SolverLadderBenchmark
from harness.tasks.connect4_ladder_v2 import FreshOpeningsLadderBenchmark
from harness.tasks.connect4_solver import Connect4Solver
from harness.tasks.connect4 import Connect4Env

torch.set_num_threads(1)
depth, think, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
group = sys.argv[4] if len(sys.argv) > 4 else "both"
module, _ = Store("store").archive.load_policy("connect4-L5-pol-00190")
module.eval()


def head(o):
    with torch.no_grad():
        r = module(torch.from_numpy(o).float().unsqueeze(0))
        return r


def q_plain(obs):
    r = head(obs)
    return (r[0] if isinstance(r, tuple) else r).squeeze(0).numpy()


if think > 0:
    from harness.budgeted_search import BudgetedSearch, PerfectConnect4Model, PolicyValueEvaluator, SearchConfig

    def pv(o):
        lg, v = head(o)
        return lg.squeeze(0).numpy(), float(v.item())

    def q(obs):
        s = BudgetedSearch(PolicyValueEvaluator(pv, 7), PerfectConnect4Model(6, 7),
                           SearchConfig(node_budget=think, dirichlet_noise=0.0, select_by="visits"))
        return np.asarray(s.run(obs).visit_counts, dtype=float)
else:
    q = q_plain

bench = FreshOpeningsLadderBenchmark()
groups = {"standard": bench.standard, "fresh": bench.fresh}
if group != "both":
    groups = {group: groups[group]}
solver = Connect4Solver(max_depth=depth)
res = {"depth": depth, "think": think, "games": {}}
t0 = time.time()
for name, openings in groups.items():
    w = d = l = 0
    rows = []
    for first in (True, False):
        for op in openings:
            win = SolverLadderBenchmark._play(q, solver, op, first)
            r = 0.5 if win == 0 else (1.0 if (win == 1) == first else 0.0)
            w += r == 1.0; d += r == 0.5; l += r == 0.0
            rows.append([list(op), first, r])
    n = w + d + l
    res["games"][name] = {"wins": int(w), "draws": int(d), "losses": int(l), "n": int(n),
                          "points_share": (w + 0.5 * d) / n, "rows": rows}
    print(name, depth, think, w, d, l, (w + 0.5 * d) / n, round(time.time() - t0), flush=True)
    json.dump(res, open(out, "w"))
res["seconds"] = round(time.time() - t0)
json.dump(res, open(out, "w"))
