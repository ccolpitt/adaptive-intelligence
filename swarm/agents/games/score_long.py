"""Score one archived policy on the 120 fresh openings (ladder v2, no search).
usage: score_long.py STORE_ROOT POLICY_ID OUT.json   (run from the games worktree)"""
import json, sys, time
import numpy as np, torch
sys.path.insert(0, ".")
from harness.improvement_loop import Store
from harness.tasks.connect4_ladder_v2 import FreshOpeningsLadderBenchmark
torch.set_num_threads(1)
root, pid, out = sys.argv[1:4]
module, _ = Store(root).archive.load_policy(pid); module.eval()
def q(obs):
    with torch.no_grad():
        o = module(torch.from_numpy(obs).float().unsqueeze(0))
        return (o[0] if isinstance(o, tuple) else o).squeeze(0).numpy()
t = time.time()
r = FreshOpeningsLadderBenchmark().score(q)
d = {"policy": pid, "fresh_score": r.score, "standard_score": r.detail["standard_score"],
     "fresh_two_move": r.detail["fresh_two_move_score"], "fresh_three_move": r.detail["fresh_three_move_score"],
     "per_rung_fresh": r.detail["per_rung"], "seconds": round(time.time() - t)}
json.dump(d, open(out, "w"), indent=1); print(d)
