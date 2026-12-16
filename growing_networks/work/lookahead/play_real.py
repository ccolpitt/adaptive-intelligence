"""A trained network (one look) against the harness's own perfect-play program looking DEPTH plies ahead
(the same program and the same 14 standard + 120 fresh openings, both seats, as mastery.py of exp-140).
usage: play_real.py CKPT.pt DEPTH OUT.json [CH]      (CKPT 'champion' = the champion itself)
Run from the main repository root."""
import sys, json, time
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/lookahead")
from lklib import *
from harness.tasks.connect4_ladder import SolverLadderBenchmark
from harness.tasks.connect4_ladder_v2 import FreshOpeningsLadderBenchmark
from harness.tasks.connect4_solver import Connect4Solver

ck, depth, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
ch = int(sys.argv[4]) if len(sys.argv) > 4 else 64
if ck == "champion":
    net = champion_net()
else:
    net = Net(ch, 2 * ch); sd = torch.load(ck); sd = {k: v for k, v in sd.items() if not k.startswith("wm.")}
    net.load_state_dict(sd); net.eval()


def q(obs):
    with torch.no_grad():
        return net(torch.from_numpy(obs).float().unsqueeze(0))[0].squeeze(0).numpy()


bench = FreshOpeningsLadderBenchmark()
solver = Connect4Solver(max_depth=depth)
res = {"ckpt": ck, "depth": depth, "games": {}}
t0 = time.time()
for name, ops in (("standard", bench.standard), ("fresh", bench.fresh)):
    w = d = l = 0
    for first in (True, False):
        for op in ops:
            win = SolverLadderBenchmark._play(q, solver, op, first)
            r = 0.5 if win == 0 else (1.0 if (win == 1) == first else 0.0)
            w += r == 1.0; d += r == 0.5; l += r == 0.0
    n = w + d + l
    res["games"][name] = {"wins": int(w), "draws": int(d), "losses": int(l), "n": int(n), "points_share": (w + 0.5 * d) / n}
tot = {k: sum(res["games"][g][k] for g in res["games"]) for k in ("wins", "draws", "losses", "n")}
tot["points_share"] = (tot["wins"] + 0.5 * tot["draws"]) / tot["n"]
res["games"]["all"] = tot; res["seconds"] = round(time.time() - t0)
json.dump(res, open(out, "w")); print(json.dumps(res["games"]["all"]), flush=True)
