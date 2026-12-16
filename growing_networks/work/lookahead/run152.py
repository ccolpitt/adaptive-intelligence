"""exp-152: what limits one-look strength (size, data, unseen positions).
usage: run152.py DATADIR OUT.jsonl CH N SEED [EPOCHS] [WM]
Trains a fresh network (CH channels, 2*CH hidden) on N champion-reached + N/2 random-play teacher-labelled
positions (+ mirror) and measures agreement with the teacher on the two held-out sets, plus play against
my 8-ply and 12-ply C programs. WM = world-model weight (exp-154)."""
import sys, time, json
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/lookahead")
from lklib import *

data, out, ch, N, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
epochs = int(sys.argv[6]) if len(sys.argv) > 6 else 6
wm = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
assert 13500 <= seed <= 13599 or seed < 100
torch.manual_seed(seed)
t0 = time.time()
tc, tr = load_ds(f"{data}/train_champ.npz"), load_ds(f"{data}/train_rand.npz")
sub = lambda d, n: {k: v[:n] for k, v in d.items()}
tr_d = cat([sub(tc, N), sub(tr, N // 2)])
tr_d = cat([tr_d, mirror_ds(tr_d)])
hc, hr = load_ds(f"{data}/held_champ.npz"), load_ds(f"{data}/held_rand.npz")
net = Net(ch, 2 * ch, worldmodel=wm > 0)
hist = train(net, tr_d, epochs=epochs, lr=2e-3, seed=seed, wm_weight=wm)
res = {"ch": ch, "hid": 2 * ch, "N_champ": N, "N_rand": N // 2, "seed": seed, "epochs": epochs, "wm": wm,
       "weights": net.n_weights(), "train_seconds": round(time.time() - t0),
       "final_loss": hist[-1]["loss"],
       "held_champ": agreement(net, hc), "held_rand": agreement(net, hr)}
st, fr = openings()
for D in (8, 12):
    w = play_vs_c(net, D, st + fr)
    res[f"vs_C{D}"] = {"wdl": w, "share": share(w)}
res["total_seconds"] = round(time.time() - t0)
open(out, "a").write(json.dumps(res) + "\n")
print(json.dumps(res), flush=True)
