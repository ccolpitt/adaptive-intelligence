"""Check c4lib against the Python solver of the harness (exact) and the env's observation."""
import sys, random, time
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence")
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/lookahead")
import numpy as np
from harness.tasks.connect4 import Connect4Env
from harness.tasks.connect4_solver import Connect4Solver, BitBoard, WIN_BASE
import c4lib

random.seed(13500)
bad = 0; n = 0; t_c = 0; t_p = 0
for trial in range(60):
    env = Connect4Env(); env.reset()
    target = random.randint(14, 22)
    while not env.done and int(np.count_nonzero(env.board)) < target:
        env.step(random.choice(env.legal_actions()))
    if env.done: continue
    bb = BitBoard.from_array(env.board, env.current_player)
    assert np.allclose(c4lib.to_obs(bb.position, bb.mask), env.obs()), "obs mismatch"
    t = time.time(); ms = c4lib.move_scores(bb.position, bb.mask, bb.plies); t_c += time.time() - t
    t = time.time(); ev = Connect4Solver(None).evaluate_moves(env.board, env.current_player); t_p += time.time() - t
    for e in ev:
        # python: +-(WIN_BASE - ply) ; C: +-(100 - ply); same ply numbering
        ps = e.score
        cs = ms[e.col]
        conv = (100 - (WIN_BASE - ps)) if ps > 1000 else (-(100 - (WIN_BASE + ps)) if ps < -1000 else 0)
        n += 1
        if conv != cs:
            bad += 1; print("MISMATCH", bb.plies, e.col, ps, conv, cs)
print("moves compared", n, "mismatches", bad, "C seconds", round(t_c, 2), "python seconds", round(t_p, 2))
