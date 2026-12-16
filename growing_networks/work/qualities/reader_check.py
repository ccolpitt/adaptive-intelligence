"""q07: does the choice of reader change the world-model score? Linear (ridge) reader against a small reader with one hidden layer (8 tanh units, Adam 300 steps, 5-fold cross-validated).
Usage: reader_check.py --seeds 12370 ... Writes results/q07.jsonl (appends)."""
import sys, os, json, argparse, copy
import numpy as np, torch
import ql, cell
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", required=True); ap.add_argument("--out", default="q07"); a = ap.parse_args()


def mlp_acc(Hm, col, seed, folds=5):
    n = len(col); K = int(col.max()) + 1
    p = np.random.default_rng(seed + 77).permutation(n); right = 0
    Hm = (Hm - Hm.mean(0)) / (Hm.std(0) + 1e-6)
    for f in range(folds):
        te = p[f::folds]; tr = np.setdiff1d(p, te)
        g = torch.Generator().manual_seed(seed + f)
        W1 = torch.nn.Parameter(torch.randn(Hm.shape[1], 8, generator=g) * 0.3); b1 = torch.nn.Parameter(torch.zeros(8))
        W2 = torch.nn.Parameter(torch.randn(8, K, generator=g) * 0.3); b2 = torch.nn.Parameter(torch.zeros(K))
        X = torch.tensor(Hm, dtype=torch.float32); y = torch.tensor(col)
        opt = torch.optim.Adam([W1, b1, W2, b2], lr=0.03)
        for _ in range(300):
            opt.zero_grad(); l = torch.nn.functional.cross_entropy(torch.tanh(X[tr] @ W1 + b1) @ W2 + b2, y[tr]) + 1e-3 * (W1 ** 2).sum(); l.backward(); opt.step()
        with torch.no_grad(): right += int((torch.tanh(X[te] @ W1 + b1) @ W2 + b2).argmax(1).eq(y[te]).sum())
    return right / n


def hid(net, world):
    d = world.data[world.S["T"]]
    with torch.no_grad(): return net.hidden(d["X"]).numpy()[:, net.alive.numpy() > 0]


path = os.path.join(HERE, "results", a.out + ".jsonl")
for seed in a.seeds:
    for s in ("arith", "bracket"):
        for w in ("fixed_alone", "related_first", "aux_true", "grown_alone", "control_shuffled_related"):
            out, net, world, fresh = cell.run_cell(s, w, seed, want_net=True)
            col = world.wquantity()[0]
            H = hid(net, world)
            base = copy.deepcopy(fresh); k = net.nalive(); base.alive.zero_(); base.alive[:k] = 1; H0 = hid(base, world)
            lin, lin0 = ql._reader_acc(H, col, seed), ql._reader_acc(H0, col, seed)
            nl, nl0 = mlp_acc(H, col, seed), mlp_acc(H0, col, seed)
            r = dict(set=s, way=w, seed=seed, Mx_linear=lin - lin0, Mx_small_mlp=nl - nl0, M_linear=lin, M_mlp=nl, breadth=out["breadth"], D=out["D"], H_other=out["H_other"], H_same=out["H_same"])
            open(path, "a").write(json.dumps(r) + "\n"); print(r, flush=True)
