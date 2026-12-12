"""Is 0.705 a property of the champion or of the 14 fixed openings it was selected on?
Scores every promoted L5 champion, bare, on the standard ladder and on a ladder
with 28 NEW two-move openings (seed 4242; none in the standard set). Own file; the
protected benchmark is not touched (subclass swaps the opening list only)."""
import json, sys, pathlib, itertools
import numpy as np, torch
from harness.improvement_loop import Store
from harness.tasks.connect4_ladder import SolverLadderBenchmark, _fixed_openings
torch.set_num_threads(2)
store = Store("store")
std = SolverLadderBenchmark()
used = set(std.openings)
rng = np.random.default_rng(4242)
fresh = []
while len(fresh) < 28:
    p = (int(rng.integers(0, 7)), int(rng.integers(0, 7)))
    if p not in used and p not in fresh: fresh.append(p)
new = SolverLadderBenchmark(); new.openings = fresh
from harness.benchmark_reference import solver_as_policy
def champ():
    m, _ = store.archive.load_policy("connect4-L5-pol-00190"); m.eval()
    def q(o):
        with torch.no_grad(): return m(torch.from_numpy(o).float().unsqueeze(0))[0].squeeze(0).numpy()
    return q
players = {"champion pol-00190": champ(), "solver depth 4": solver_as_policy(4), "solver depth 8": solver_as_policy(8)}
rows = []
for name, q in players.items():
    a = std.score(q); b = new.score(q)
    rows.append({"player": name, "standard": a.score, "fresh": b.score, "fresh_per_rung": b.detail["per_rung"]})
    print(json.dumps(rows[-1]), flush=True)
pathlib.Path(__file__).parent.joinpath("out/fresh_openings.json").write_text(json.dumps({"fresh_openings": fresh, "rows": rows}, indent=1))
