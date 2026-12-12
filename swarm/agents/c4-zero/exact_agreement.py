"""How often does a policy's one-look move keep the game-theoretic result?

For positions of 18 to 24 stones (few enough that the exact solver answers in
about a second), find the exact result of every legal move (win / draw / loss
for the mover, under perfect play) and ask whether the policy's move reaches
the best result available. Reported for all positions and for 'decisive' ones,
where legal moves differ in result (a wrong move costs something).

usage: exact_agreement.py POLICY_ID N_POSITIONS OUT.json [seed]
Positions come from the policy playing both sides: four random opening moves,
then its own move 85% of the time and a random move 15% of the time.
Run from the repository root of a worktree (imports harness from there).
"""
import json, random, sys, time
import numpy as np, torch
sys.path.insert(0, ".")
from harness.improvement_loop import Store
from harness.tasks.connect4_solver import BitBoard, Connect4Solver, WIDTH, HEIGHT, H1

torch.set_num_threads(1)
POL, N, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 7
root = sys.argv[5] if len(sys.argv) > 5 else "store"
if POL != "random":
    module, _ = Store(root).archive.load_policy(POL)
    module.eval()


def obs_of(bb):
    o = np.zeros((2, HEIGHT, WIDTH), dtype=np.float32)
    for c in range(WIDTH):
        for r in range(HEIGHT):
            bit = 1 << (c * H1 + r)
            if bb.mask & bit:
                o[0 if bb.position & bit else 1, HEIGHT - 1 - r, c] = 1.0
    return o


def policy_move(bb):
    if POL == "random":
        return random.choice(bb.legal_moves())
    with torch.no_grad():
        out = module(torch.from_numpy(obs_of(bb)).unsqueeze(0))
        lg = (out[0] if isinstance(out, tuple) else out).squeeze(0).numpy()
    legal = bb.legal_moves()
    return max(legal, key=lambda c: lg[c])


def result_class(score):
    return 1 if score > 0 else (-1 if score < 0 else 0)


rng = random.Random(SEED)
solver = Connect4Solver()
rows, t0 = [], time.time()
while len(rows) < N:
    bb = BitBoard()
    while bb.plies < 42:
        legal = bb.legal_moves()
        if any(bb.is_winning_move(c) for c in legal) and bb.plies >= 4:
            break
        if 18 <= bb.plies <= 24 and rng.random() < 0.35 and len(rows) < N:
            depth = 42 - bb.plies
            vals = {}
            for c in legal:
                if bb.is_winning_move(c):
                    vals[c] = 1
                else:
                    vals[c] = result_class(-solver._negamax(bb.play(c), depth - 1, -10000, 10000))
            best = max(vals.values())
            mv = policy_move(bb)
            rows.append({"plies": bb.plies, "best": best, "kept": vals[mv] == best,
                         "decisive": len(set(vals.values())) > 1,
                         "losing_move_chosen": vals[mv] < best})
            if len(rows) % 20 == 0:
                print(len(rows), round(time.time() - t0), flush=True)
        if bb.plies < 4 or rng.random() < 0.15:
            mv = rng.choice(legal)
        else:
            mv = policy_move(bb)
        bb = bb.play(mv)
    solver._tt.clear() if len(solver._tt) > 3_000_000 else None


def rate(sel):
    s = [r for r in rows if sel(r)]
    return {"n": len(s), "kept": round(sum(r["kept"] for r in s) / max(1, len(s)), 4)}


summary = {"policy": POL, "positions": len(rows), "seed": SEED,
           "all": rate(lambda r: True), "decisive": rate(lambda r: r["decisive"]),
           "best_is_win": rate(lambda r: r["best"] == 1 and r["decisive"]),
           "best_is_draw": rate(lambda r: r["best"] == 0 and r["decisive"]),
           "seconds": round(time.time() - t0)}
json.dump({"summary": summary, "rows": rows}, open(OUT, "w"))
print(json.dumps(summary))
