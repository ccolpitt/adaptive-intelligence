"""How many fresh openings does evaluation version 2 need? (Reads nothing from
the protected scorer; subclasses the benchmark in this file only.)

Plays the champion (no search) and a slightly different copy of it (small
random noise added to the weights, to stand in for 'a policy that is a little
better or worse') on a pool of openings, every game recorded one by one. From
those games it measures:
  1. the spread of the headline score when the openings are drawn at random
     (how much of a score is the luck of which openings were used);
  2. the spread of the DIFFERENCE between two policies played on the same
     openings (paired), against played on different openings (unpaired);
  3. from those, the number of openings needed to tell a 0.05 difference.

usage (from the worktree): variance_probe.py   -> out/variance_probe.json
"""
import sys, json, pathlib, time, copy
import numpy as np, torch
sys.path.insert(0, ".")
from harness.improvement_loop import Store
from harness.tasks.connect4_ladder import SolverLadderBenchmark, _fixed_openings
from harness.tasks.connect4 import Connect4Env
from harness.tasks.connect4_solver import Connect4Solver

torch.set_num_threads(1)
OUT = pathlib.Path("/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/connect-four/out")
OUT.mkdir(exist_ok=True)
RUNGS = [1, 2, 3, 4, 5, 6]

std = set(_fixed_openings())
rng = np.random.default_rng(777001)  # pool seed, recorded
pool = []
for a in range(7):
    for b in range(7):
        if (a, b) not in std:
            pool.append((a, b))          # every two-move opening not in version 1: 42
while len(pool) < 200:
    o = tuple(int(x) for x in rng.integers(0, 7, size=3))
    # a column can hold 6 discs, three moves never fill one; any triple is legal
    if o not in pool:
        pool.append(o)
pool = [tuple(o) for o in pool]


def play(q, solver, opening, policy_first):
    env = Connect4Env(); env.reset()
    for c in opening:
        env.step(c)
    while not env.done:
        legal = env.legal_actions()
        if (env.current_player == 1) == policy_first:
            qq = q(env.obs()); m = np.full(env.cols, -np.inf); m[legal] = qq[legal]
            env.step(int(np.argmax(m)))
        else:
            env.step(solver.best_move(env.board, env.current_player))
    return 0.5 if env.winner == 0 else (1.0 if (env.winner == 1) == policy_first else 0.0)


def games(q):
    """array [rung, opening, seat] of game scores"""
    g = np.zeros((len(RUNGS), len(pool), 2))
    for ri, d in enumerate(RUNGS):
        solver = Connect4Solver(max_depth=d)
        for oi, o in enumerate(pool):
            for si, first in enumerate((True, False)):
                g[ri, oi, si] = play(q, solver, o, first)
    return g


store = Store("store")
module, _ = store.archive.load_policy("connect4-L5-pol-00190"); module.eval()


def qof(m):
    def q(o):
        with torch.no_grad():
            return m(torch.from_numpy(o).float().unsqueeze(0))[0].squeeze(0).numpy()
    return q


t0 = time.time()
base_file = OUT / "variance_probe_champion.npy"
if base_file.exists():
    base = np.load(base_file)
else:
    base = games(qof(module)); np.save(base_file, base)
print("champion done", round(time.time() - t0), flush=True)
# a nearby policy: same network, weights nudged
sd_noise = float(sys.argv[1]) if len(sys.argv) > 1 else 0.02
torch.manual_seed(1)
module2 = copy.deepcopy(module)
with torch.no_grad():
    for p in module2.parameters():
        p.add_(torch.randn_like(p) * sd_noise * (float(p.std()) if p.numel() > 1 else 0.0))
near = games(qof(module2)); print("near done", round(time.time() - t0), flush=True)
np.save(OUT / "variance_probe_champion.npy", base); np.save(OUT / "variance_probe_near.npy", near)

# per-opening headline contribution: mean over rungs and seats
a = base.mean(axis=(0, 2)); b = near.mean(axis=(0, 2))
res = {"pool_size": len(pool), "champion_score_on_pool": float(a.mean()), "near_score_on_pool": float(b.mean()),
       "weight_noise": sd_noise, "per_game_sd_champion": float(base.std()),
       "per_opening_sd_champion": float(a.std(ddof=1)), "per_opening_sd_of_difference": float((a - b).std(ddof=1)),
       "seconds": round(time.time() - t0)}
r = np.random.default_rng(5)
rows = []
for k in (14, 28, 42, 56, 84, 112, 150, 200):
    s_single, s_pair, s_unp = [], [], []
    for _ in range(2000):
        i = r.choice(len(pool), k, replace=False)
        s_single.append(a[i].mean())
        s_pair.append((a[i] - b[i]).mean())
        j = r.choice(len(pool), k, replace=False)
        s_unp.append(a[i].mean() - b[j].mean())
    rows.append({"openings": k, "games": k * 2 * 6, "sd_score": float(np.std(s_single)),
                 "sd_diff_paired": float(np.std(s_pair)), "sd_diff_unpaired": float(np.std(s_unp))})
res["by_openings"] = rows
res["true_difference_champion_minus_near"] = float(a.mean() - b.mean())
(OUT / "variance_probe.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
