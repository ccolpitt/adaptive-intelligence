"""Solve a fixed set of Connect Four positions exactly (no training; cached).
usage (from the games worktree):  python swarm/agents/games/solve_positions.py N OUT.json
Positions: games of uniformly random play (seed 7001), each stopped after a random number of moves from 8 to 30,
not finished. For each: the exact value (from the mover's side: +1 win, 0 draw, -1 loss) of every legal move."""
import json
import sys
import time
import numpy as np
sys.path.insert(0, ".")
from harness.tasks.connect4 import Connect4Env
from harness.tasks.connect4_solver import Connect4Solver, WIN_BASE

n, out = int(sys.argv[1]), sys.argv[2]
rng = np.random.default_rng(7001)
rows, t0 = [], time.time()
try:
    rows = json.load(open(out))["positions"]
except Exception:
    pass
rng_state_skip = len(rows)
while len(rows) < n:
    env = Connect4Env(); env.reset()
    stop = int(rng.integers(16, 31))
    for _ in range(stop):
        if env.done:
            break
        env.step(int(rng.choice(env.legal_actions())))
    if env.done:
        continue
    k = len(rows)
    ev = Connect4Solver().evaluate_moves(env.board.copy(), env.current_player)
    vals = {e.col: (1 if e.score > 1000 else -1 if e.score < -1000 else 0) for e in ev}
    rows.append({"board": env.board.tolist(), "player": int(env.current_player), "plies": stop, "vals": vals})
    if len(rows) % 5 == 0:
        json.dump({"positions": rows}, open(out, "w"))
        print(len(rows), round(time.time() - t0), flush=True)
json.dump({"positions": rows}, open(out, "w"))
print("done", len(rows), round(time.time() - t0))
