"""Make exactly solved Connect Four positions for the k-moves-ahead test.

usage: gen_positions.py SOURCE N SEED OUT.json [MINPLY MAXPLY]
SOURCE  champion  - games of the champion against itself, each move random with probability 0.2 and
                    otherwise its own choice (from a random 2-3 move opening); positions it reaches
        random    - uniformly random legal moves (positions the champion never chose to reach)
Every position seen at plies MINPLY..MAXPLY (default 10..30) is solved exactly for every move
(C solver, node limit 40 million per move; positions that hit the limit are dropped).
Seeds must be inside 13500..13599."""
import sys, json, time, random
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence")
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/lookahead")
import numpy as np, torch
torch.set_num_threads(1)
import c4lib
from harness.improvement_loop import Store

source, N, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
minply = int(sys.argv[5]) if len(sys.argv) > 5 else 10
maxply = int(sys.argv[6]) if len(sys.argv) > 6 else 30
assert 13500 <= seed <= 13599
rng = random.Random(seed)
module, _ = Store("/local/home/cmcol/projects/adaptive-intelligence/store").archive.load_policy("connect4-L5-pol-00190")
module.eval()


def champion_move(pos, mask):
    obs = c4lib.to_obs(pos, mask)
    with torch.no_grad():
        r = module(torch.from_numpy(obs).float().unsqueeze(0))
    q = (r[0] if isinstance(r, tuple) else r).squeeze(0).numpy()
    lg = c4lib.legal(mask)
    return max(lg, key=lambda c: q[c])


seen = set(); rows = []; t0 = time.time(); games = 0
while len(rows) < N and time.time() - t0 < 3000:
    games += 1
    pos = mask = 0; plies = 0
    opening = rng.randint(2, 3)
    while True:
        lg = c4lib.legal(mask)
        if not lg: break
        if plies < opening or source == "random" or rng.random() < 0.2:
            c = rng.choice(lg)
        else:
            c = champion_move(pos, mask)
        if c4lib.is_win(pos, mask, c): break
        pos, mask = c4lib.play(pos, mask, c); plies += 1
        if minply <= plies <= maxply and (pos, mask) not in seen and rng.random() < 0.35:
            seen.add((pos, mask))
            ms = c4lib.move_scores(pos, mask, plies, 40_000_000)
            if any(v is None for v in ms.values()):
                continue
            rows.append({"pos": pos, "mask": mask, "plies": plies, "scores": {str(c): v for c, v in ms.items()}})
            if len(rows) % 200 == 0:
                print(len(rows), games, round(time.time() - t0), flush=True)
                json.dump({"source": source, "seed": seed, "rows": rows}, open(out, "w"))
json.dump({"source": source, "seed": seed, "rows": rows, "games": games, "seconds": round(time.time() - t0)}, open(out, "w"))
print("done", len(rows), games, round(time.time() - t0))
