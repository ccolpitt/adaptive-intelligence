"""exp-153: distil a 12-ply teacher into the champion's network (no search at play time), with DAgger rounds.
usage: run153.py DATADIR CKPTDIR OUT.jsonl SEED [ROUNDS] [WM]
Round 0: fine-tune the champion on teacher-labelled positions (train_champ + train_rand + mirror).
Round r >= 1: the current net plays (10% random moves) -> NEW positions -> teacher labels -> added -> train on all.
After each round: agreement with the teacher on both held-out sets and one-look play against my C programs
(6, 8, 10 and 12 plies; 268 games each). Weights go to CKPTDIR (scratch, never git)."""
import sys, time, json
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/lookahead")
from lklib import *

data, ck, out, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
rounds = int(sys.argv[5]) if len(sys.argv) > 5 else 2
wm = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
assert 13500 <= seed <= 13599
os.makedirs(ck, exist_ok=True)
torch.manual_seed(seed)
st, fr = openings(); ban = [tuple(o) for o in st + fr]
hc, hr = load_ds(f"{data}/held_champ.npz"), load_ds(f"{data}/held_rand.npz")
tc, tr = load_ds(f"{data}/train_champ.npz"), load_ds(f"{data}/train_rand.npz")
net = champion_net()
if wm > 0:
    net.wm = nn.Sequential(nn.Linear(64 * 42, 256), nn.ReLU(), nn.Linear(256, 7 * 84 + 7))


def report(tag, extra):
    rec = {"tag": tag, "seed": seed, "wm": wm, "held_champ": agreement(net, hc), "held_rand": agreement(net, hr)}
    for D in (6, 8, 10, 12):
        w = play_vs_c(net, D, st + fr); rec[f"vs_C{D}"] = {"wdl": w, "share": share(w)}
    rec.update(extra)
    open(out, "a").write(json.dumps(rec) + "\n"); print(json.dumps(rec), flush=True)


pass
pool = cat([tc, tr])
pool = cat([pool, mirror_ds(pool)])
t0 = time.time()
for r in range(rounds + 1):
    if r > 0:
        ch = lambda p, m: net_move(net, p, m)
        newpos = make_positions(ch, 15000, seed * 10 + r, eps=0.1, ban=ban)
        nd = label(newpos, 12)
        pool = cat([pool, nd, mirror_ds(nd)])
    train(net, pool, epochs=5 if r == 0 else 3, lr=3e-4, seed=seed + r, wm_weight=wm, log=sys.stdout)
    torch.save(net.state_dict(), f"{ck}/net_s{seed}_r{r}.pt")
    report(f"round{r}", {"train_positions": int(len(pool["pos"])), "elapsed": round(time.time() - t0)})
