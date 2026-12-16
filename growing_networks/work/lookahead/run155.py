"""exp-155: teach the champion only what the 12-ply search provably knows (forced wins and forced losses
inside the horizon); everywhere else its own preferences are the target. DAgger rounds as in exp-153.
usage: run155.py DATADIR CKPTDIR OUT.jsonl SEED [ROUNDS]"""
import sys, time, json
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/lookahead")
from lklib import *
from forced import targets_forced

data, ck, out, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
rounds = int(sys.argv[5]) if len(sys.argv) > 5 else 2
assert 13500 <= seed <= 13599
os.makedirs(ck, exist_ok=True)
torch.manual_seed(seed)
st, fr = openings()
ban = [tuple(o) for o in st + fr]
hc, hr = load_ds(f"{data}/held_champ.npz"), load_ds(f"{data}/held_rand.npz")
tc, tr = load_ds(f"{data}/train_champ.npz"), load_ds(f"{data}/train_rand.npz")
ref = champion_net()
net = champion_net()


def prior(d):
    lg = policy_scores(ref, d["pos"], d["mask"])
    with torch.no_grad():
        v = np.concatenate([ref(torch.from_numpy(obs_batch(d["pos"][i:i + 2048], d["mask"][i:i + 2048])))[1].numpy()
                            for i in range(0, len(d["pos"]), 2048)])
    return lg, v


def report(tag, extra):
    rec = {"exp": 155, "tag": tag, "seed": seed, "held_champ": agreement(net, hc), "held_rand": agreement(net, hr)}
    for D in (6, 8, 10, 12):
        w = play_vs_c(net, D, st + fr)
        rec[f"vs_C{D}"] = {"wdl": w, "share": share(w)}
    rec.update(extra)
    open(out, "a").write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


pool = cat([tc, tr])
pool = cat([pool, mirror_ds(pool)])
t0 = time.time()
for r in range(rounds + 1):
    if r > 0:
        ch = lambda p, m: net_move(net, p, m)
        newpos = make_positions(ch, 15000, seed * 10 + r, eps=0.1, ban=ban)
        nd = label(newpos, 12)
        pool = cat([pool, nd, mirror_ds(nd)])
    lg, v = prior(pool)
    tg = targets_forced(pool, lg, v)
    train(net, pool, epochs=4 if r == 0 else 3, lr=2e-4, seed=seed + r, tg=tg, log=sys.stdout)
    torch.save(net.state_dict(), f"{ck}/net155_s{seed}_r{r}.pt")
    report(f"round{r}", {"train_positions": int(len(pool["pos"])), "elapsed": round(time.time() - t0)})
