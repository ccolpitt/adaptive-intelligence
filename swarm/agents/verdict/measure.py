"""Score the champion on the ladder under named search configurations.
usage: measure.py NAME [NAME...]   results -> out/NAME.json (skipped if present)
NAMEs: bare | pv<budget>[v|q]  -> correct two-head search (PolicyValueEvaluator), select by visits (default) or value(q)
       old<budget>            -> the path cycle_loop used during exp-029: make_search over move-head logits, select_by=value
"""
import sys, json, time, pathlib
import numpy as np, torch
from harness.improvement_loop import Store
from harness.tasks.connect4_ladder import SolverLadderBenchmark
from harness.budgeted_search import (BudgetedSearch, PerfectConnect4Model, PolicyValueEvaluator,
                                     SearchConfig, make_search)
torch.set_num_threads(2)
import os
OUT = pathlib.Path(__file__).parent / os.environ.get("OUTDIR", "out")
POL = "connect4-L5-pol-00190"
import os
store = Store(os.environ.get("STORE", "store"))
module, meta = store.archive.load_policy(POL)
module.eval()
def logits(o):
    with torch.no_grad():
        return module(torch.from_numpy(o).float().unsqueeze(0))[0].squeeze(0).numpy()
def pv(o):
    with torch.no_grad():
        l, v = module(torch.from_numpy(o).float().unsqueeze(0))
        return l.squeeze(0).numpy(), float(v.item())
def build(name):
    if name == "bare": return logits, None
    if name.startswith("old"):
        b = int(name[3:]); s = make_search(logits, budget=b, spend_rule="puct", n_actions=7, rows=6, cols=7, dirichlet_noise=0.0, seed=0); return s, s
    b = int(name[2:].rstrip("vq")); sel = "value" if name.endswith("q") else "visits"
    s = BudgetedSearch(PolicyValueEvaluator(pv, 7), PerfectConnect4Model(6, 7),
                       SearchConfig(node_budget=b, dirichlet_noise=0.0, select_by=sel)); return s, s
for name in sys.argv[1:]:
    f = OUT / f"{name}.json"
    if f.exists(): print("skip", name); continue
    t = time.time(); q, s = build(name)
    r = SolverLadderBenchmark().score(q)
    d = {"name": name, "policy": POL, "score": r.score, "per_rung": r.detail["per_rung"],
         "seconds": round(time.time() - t)}
    if s is not None:
        d["mean_nodes_per_move"] = s.total_nodes_evaluated / max(1, s.total_moves)
        d["total_moves"] = s.total_moves; d["deepest"] = s.deepest_reached
    f.write_text(json.dumps(d, indent=1)); print(json.dumps(d), flush=True)
