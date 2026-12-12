"""Score players on connect4-benchmark@v2. usage (from the worktree): ref_v2.py NAME [NAME ...] [--slice N]
NAMEs: random centre solver1 solver2 solver4 solver8 solver10 champion
Writes out/v2_<NAME>.json (skipped if present). --slice N plays only the first N fresh openings (timing only, no file)."""
import sys, json, time, pathlib
sys.path.insert(0, ".")
import numpy as np, torch
torch.set_num_threads(1)
from harness.tasks.connect4_ladder_v2 import FreshOpeningsLadderBenchmark
from harness.benchmark_reference import solver_as_policy, random_as_policy
OUT = pathlib.Path("/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/connect-four/out")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
sl = int(sys.argv[sys.argv.index("--slice") + 1]) if "--slice" in sys.argv else None
if sl: args = [a for a in args if a != str(sl)]
def build(name):
    if name == "random": return random_as_policy(0)
    if name == "centre":
        return lambda o: np.array([0, 0, 0, 1, 0, 0, 0], dtype=float)
    if name.startswith("solver"): return solver_as_policy(int(name[6:]))
    if name == "champion":
        from harness.improvement_loop import Store
        m, _ = Store("store").archive.load_policy("connect4-L5-pol-00190"); m.eval()
        def q(o):
            with torch.no_grad(): return m(torch.from_numpy(o).float().unsqueeze(0))[0].squeeze(0).numpy()
        return q
    raise SystemExit(name)
for name in args:
    f = OUT / f"v2_{name}.json"
    if f.exists() and not sl: print("skip", name); continue
    b = FreshOpeningsLadderBenchmark()
    if sl: b.fresh_two = b.fresh_two[:sl]; b.fresh_three = []; b.standard = b.standard[:1]
    t = time.time(); r = b.score(build(name)); sec = round(time.time() - t, 1)
    d = {"name": name, "headline_fresh": r.score, "standard": r.detail["standard_score"],
         "fresh_two_move": r.detail["fresh_two_move_score"], "fresh_three_move": r.detail["fresh_three_move_score"],
         "per_rung_fresh": r.detail["per_rung"], "standard_per_rung": r.detail["standard_per_rung"],
         "per_opening_fresh": r.detail["per_opening_fresh"], "seconds": sec}
    print(json.dumps({k: v for k, v in d.items() if k != "per_opening_fresh"}), flush=True)
    if not sl: f.write_text(json.dumps(d))
