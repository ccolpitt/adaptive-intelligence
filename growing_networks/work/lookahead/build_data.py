"""Build teacher-labelled position sets for exp-152 and exp-153 (seeds inside 13500..13599).
usage: build_data.py OUTDIR
Writes OUTDIR/{train_champ,train_rand,held_champ,held_rand}.npz (positions + teacher scores).
Teacher: 12-ply search program (c4lib.move_scores_depth)."""
import sys, time
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/lookahead")
from lklib import *

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
DEPTH = 12
st, fr = openings()
ban = [tuple(o) for o in st + fr]
net = champion_net()
chooser = lambda p, m: net_move(net, p, m)
jobs = [("train_champ", chooser, 40000, 13510), ("train_rand", None, 20000, 13511),
        ("held_champ", chooser, 3000, 13512), ("held_rand", None, 3000, 13513)]
for name, ch, n, seed in jobs:
    t = time.time()
    pos = make_positions(ch, n, seed, ban=ban)
    d = label(pos, DEPTH)
    save_ds(d, f"{out}/{name}.npz")
    print(name, len(pos), round(time.time() - t), flush=True)
