"""h005: simple tunes. Three notes from five. Same or different from a reference tune; and the same tune moved up in pitch.
   Run: cd growing_networks/work/hearing, then taskset -c 5 ../../../.venv/bin/python h005_tunes.py"""
import itertools, numpy as np, time
from common import *
from sounds import *

EID = "h005-tunes"
STEPS = 1500
RATIOS = (1.25, 1.5)          # moved up by a major third-ish and a fifth
TUNES = list(itertools.product(range(5), repeat=3))


class Emb(nn.Module):
    """order-aware: three convolutions along time, pooled to 6 segments of the clip, then a 64-neuron layer"""
    def __init__(self, ch=24):
        super().__init__()
        L, c = [], NB
        for _ in range(3):
            L += [nn.Conv1d(c, ch, 3, padding=1), nn.BatchNorm1d(ch), nn.ReLU()]; c = ch
        self.net = nn.Sequential(*L)
        self.pool = nn.AdaptiveAvgPool1d(6)
        self.f = nn.Sequential(nn.Linear(ch * 6, 64), nn.ReLU())

    def forward(self, x):
        return self.f(self.pool(self.net(x.transpose(1, 2))).flatten(1))


class Cmp(nn.Module):
    def __init__(self):
        super().__init__()
        self.e = Emb()
        self.h = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):                      # (n, 2, NF, NB)
        a, b = self.e(x[:, 0]), self.e(x[:, 1])
        return self.h(torch.cat([a, b, (a - b).abs(), a * b], 1))


def change_one(t, rng):
    t = list(t); k = int(rng.integers(3)); t[k] = (t[k] + int(rng.integers(1, 5))) % 5
    return tuple(t)


def make_pairs(n, rng, moved=None, diff_kind="one"):
    """returns waveforms (n,2,T) and labels (1 = same tune). moved: None, or ratio applied to the second clip."""
    W = np.zeros((n, 2, T), np.float32); y = rng.integers(0, 2, n)
    for i in range(n):
        t = TUNES[int(rng.integers(len(TUNES)))]
        u = t if y[i] else change_one(t, rng)
        r = 1.0 if moved is None else (moved if not isinstance(moved, tuple) else moved[int(rng.integers(len(moved)))])
        W[i, 0] = tune_clip(rng, t); W[i, 1] = tune_clip(rng, u, ratio=r)
    for k in (0, 1):
        add_noise(W[:, k], rng)
    return W, y


def feats(W):
    return np.stack([features(W[:, 0]), features(W[:, 1])], 1)


def shift_bands(X, s):
    """move the second clip down (s>0) or up (s<0) by s bands, filling with the floor value"""
    Y = X.copy(); floor = X.min()
    Y[:, 1] = floor
    if s > 0:
        Y[:, 1, :, :NB - s] = X[:, 1, :, s:]
    elif s < 0:
        Y[:, 1, :, -s:] = X[:, 1, :, :NB + s]
    else:
        Y[:, 1] = X[:, 1]
    return Y


def p_same(net, X):
    return torch.sigmoid(predict(net, X).squeeze(-1)).numpy()


def p_same_search(net, X, shifts=range(0, 9)):
    return np.max([p_same(net, shift_bands(X, s)) for s in shifts], 0)


def main():
    args = cli([9001, 9002, 9003, 9004])
    pred = {"all": [
        {"measure": "acc_plain", "arm": "A_absolute", "is": ">=", "value": 0.95},
        {"measure": "moved_same_called_same", "arm": "A_absolute", "is": "<=", "value": 0.3},
        {"measure": "acc_plain", "arm": "B_taught_moved", "is": ">=", "value": 0.9},
        {"measure": "moved_same_called_same", "arm": "B_taught_moved", "is": ">=", "value": 0.9},
        {"measure": "moved_same_called_same", "arm": "C_search_over_moves", "is": ">=", "value": 0.7},
        {"measure": "acc_plain", "arm": "C_search_over_moves", "is": ">=", "value": 0.9}]}
    register(args, dict(id=EID, question="Can a small network say whether a three-note tune (notes from five) is the same as a reference tune, and what does it do, untaught, with the same tune moved up in pitch?",
        hypothesis="A comparing network trained on same/different pairs at one pitch (different = one note changed) reaches 95% on unseen clips but calls a moved tune 'different' (at most 30% called same), because nothing taught it that moving is allowed. Teaching moved pairs as 'same' fixes it (at least 90%). A designed alternative, trying every move of the second clip by 0 to 8 bands (a band step is 9% in pitch) and taking the best match, calls moved tunes 'same' at least 70% with no moved lessons, at the price of more false 'same' answers on different tunes.",
        prediction=pred, arms={"A_absolute": "comparer trained on 3000 pairs at one pitch only", "B_taught_moved": "same, a third of the 3000 'same' pairs moved up by 1.25 or 1.5 and labelled same", "C_search_over_moves": "arm A's network with a search over moves of the second clip at test time (designed, not learned)"},
        tasks=["same_or_different_tune", "moved_tune"], seeds=args.seeds, budget={"steps": STEPS, "train_pairs": 3000, "test_pairs": 1000},
        command="cd growing_networks/work/hearing && taskset -c 5 ../../../.venv/bin/python h005_tunes.py"), "h005_tunes.py")
    arms = ["A_absolute", "B_taught_moved", "C_search_over_moves"]
    R = {"arms": {a: {k: [] for k in ("acc_plain", "same_called_same", "different_called_different", "moved_same_called_same", "moved_different_called_different", "acc_moved")} for a in arms}}
    t0 = time.time()
    for seed in args.seeds:
        setup(seed); rng = np.random.default_rng(seed * 19 + 7)
        Wtr, ytr = make_pairs(3000, rng); Xtr = feats(Wtr)
        Wm, ym = make_pairs(1000, rng, moved=RATIOS)        # moved up: same tune moved (y=1) or a different tune moved (y=0)
        Xm = feats(Wm)
        Wp, yp = make_pairs(1000, rng); Xp = feats(Wp)
        Wmt, ymt = make_pairs(1000, rng, moved=RATIOS); Xmt = feats(Wmt)
        # B's training set: replace a third of the same-pairs by moved same-pairs
        Wb, yb = make_pairs(3000, rng, moved=RATIOS); Xb = feats(Wb)
        sel = rng.random(3000) < 0.33
        Xmix = np.where(sel[:, None, None, None], Xb, Xtr); ymix = np.where(sel, yb, ytr)
        netA = Cmp(); fit(netA, Xtr, ytr.astype(np.float32), STEPS, seed, bce)
        netB = Cmp(); fit(netB, Xmix, ymix.astype(np.float32), STEPS, seed, bce)
        for arm, net, fn in (("A_absolute", netA, p_same), ("B_taught_moved", netB, p_same), ("C_search_over_moves", netA, p_same_search)):
            pp = fn(net, Xp) > 0.5; pm = fn(net, Xm) > 0.5
            A = R["arms"][arm]
            A["acc_plain"].append(float((pp == yp).mean()))
            A["same_called_same"].append(float(pp[yp == 1].mean())); A["different_called_different"].append(float((~pp[yp == 0]).mean()))
            A["moved_same_called_same"].append(float(pm[ym == 1].mean())); A["moved_different_called_different"].append(float((~pm[ym == 0]).mean()))
            A["acc_moved"].append(float((pm == ym).mean()))
        print(seed, {a: (round(R["arms"][a]["acc_plain"][-1], 3), round(R["arms"][a]["moved_same_called_same"][-1], 3)) for a in arms}, round(time.time() - t0), flush=True)
    R["chance"] = 0.5
    finish(args, EID, R, "acc_plain = share of 1000 unseen pairs (half same, half one note changed; fresh renders) right; moved_same_called_same = share of the same tune moved up by x1.25 or x1.5 called 'same' (a listener says same, so higher is more listener-like), never taught in arms A and C; chance 0.5; 4 runs (9001-9004)")


main()
