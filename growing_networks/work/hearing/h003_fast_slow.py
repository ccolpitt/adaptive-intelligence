"""h003: fast or slow. A rate reader (one number 1..7 from 4 evenly spaced beeps), then 'which of two clips is faster' by placing
   the reader in front of a part that already knows 'less' on numbers, no labelled clip pairs.
   cd growing_networks/work/hearing && taskset -c 5 ../../../.venv/bin/python h003_fast_slow.py"""
import numpy as np, time
from common import *
from sounds import *

EID = "h003-fast-slow"
STEPS = 1500


class Less(nn.Module):
    """the part that knows 'less' on numbers: two thermometer-coded numbers (7+7) -> is the first smaller than the second"""
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(14, 16), nn.ReLU(), nn.Linear(16, 1))
    def forward(self, x):
        return self.f(x)


class Pair(nn.Module):
    """direct control: same body for both clips, head on [a, b, a-b]; trained on labelled clip pairs"""
    def __init__(self):
        super().__init__()
        self.body = Conv1(32)
        self.head = nn.Sequential(nn.Linear(96, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x):                 # x: (n, 2, NF, NB)
        a, b = self.body(x[:, 0]), self.body(x[:, 1])
        return self.head(torch.cat([a, b, a - b], 1))


def pairs(X, lev, n, rng):
    """n pairs of different-level clips: returns index arrays i, j and label 1 when clip i is faster (higher level)"""
    i = rng.integers(0, len(X), n); j = rng.integers(0, len(X), n)
    keep = lev[i] != lev[j]
    return i[keep], j[keep], (lev[i[keep]] > lev[j[keep]]).astype(np.float32)


def via_less(less, reader_out_a, reader_out_b):
    a = np.clip(np.rint(reader_out_a), 1, 7).astype(int); b = np.clip(np.rint(reader_out_b), 1, 7).astype(int)
    x = torch.from_numpy(np.concatenate([therm(b), therm(a)], 1))        # 'is b less than a' = a is faster
    with torch.no_grad():
        return (less(x).squeeze(-1) > 0).numpy().astype(np.float32)


def main():
    args = cli([7001, 7002, 7003, 7004])
    pred = {"all": [
        {"measure": "less_on_numbers", "arm": "reader_all", "is": ">=", "value": 0.99},
        {"measure": "rate_exact", "arm": "reader_all", "is": ">=", "value": 0.8},
        {"measure": "pair_acc", "arm": "reader_all", "is": ">=", "value": 0.95},
        {"measure": "pair_acc_with_held4", "arm": "reader_hold4", "is": ">=", "value": 0.85},
        {"measure": "pair_acc", "arm": "direct_200_pairs", "is": "<", "than_arm": "reader_all", "times": 1.0}]}
    register(args, dict(id=EID, question="Can the rate of evenly spaced beeps be read as one number, and does placing that reader in front of a part that knows 'less' on numbers answer 'which of two clips is faster' with no labelled clip pairs, including for a rate never shown?",
        hypothesis="As counting lines then 'which has more' gave 93.5%, a rate reader that answers with one number (1 slowest to 7 fastest) feeds a part trained only on pairs of numbers. Accuracy over unseen pairs of different-rate clips is at least 95%; with level 4 never shown to the reader, pairs that include level 4 are still at least 85%; a network trained directly on 200 labelled clip pairs does worse than the reader route.",
        prediction=pred, arms={"reader_all": "rate reader trained on all 7 levels (2000 clips, one number, squared error), then the number part", "reader_hold4": "same but no training clip had level 4", "direct_200_pairs": "control: one network trained on 200 labelled pairs of clips", "direct_2000_pairs": "control: same with 2000 labelled pairs"},
        tasks=["rate", "less"], seeds=args.seeds, budget={"steps": STEPS, "train_clips": 2000, "test_pairs": "about 3000"},
        command="cd growing_networks/work/hearing && taskset -c 5 ../../../.venv/bin/python h003_fast_slow.py"), "h003_fast_slow.py")
    arms = ["reader_all", "reader_hold4", "direct_200_pairs", "direct_2000_pairs"]
    R = {"arms": {a: {"pair_acc": [], "pair_acc_with_held4": [], "pair_acc_adjacent_levels": [], "pair_acc_gap_ge3": []} for a in arms}}
    for a in ("reader_all", "reader_hold4"):
        R["arms"][a].update(rate_exact=[], rate_within1=[], less_on_numbers=[], held4_mean_answer=[])
    t0 = time.time()
    for seed in args.seeds:
        setup(seed); rng = np.random.default_rng(seed * 13 + 5)
        # the number part: all 49 ordered pairs of numbers 1..7, thermometer coded
        va = rng.integers(1, 8, 4000); vb = rng.integers(1, 8, 4000)
        less = Less(); fit(less, np.concatenate([therm(vb), therm(va)], 1), (va > vb).astype(np.float32), 800, seed, bce, bs=128)
        ta = np.repeat(np.arange(1, 8), 7); tb = np.tile(np.arange(1, 8), 7)
        with torch.no_grad():
            lo = (less(torch.from_numpy(np.concatenate([therm(tb), therm(ta)], 1))).squeeze(-1) > 0).numpy()
        l_acc = float((lo == (ta > tb)).mean())
        Xte, lte = rate_data(2000, rng)
        i, j, y = pairs(Xte, lte, 4000, rng)
        gap = np.abs(lte[i] - lte[j]); with4 = (lte[i] == 4) | (lte[j] == 4)
        def score(arm, p):
            c = (p == y)
            A = R["arms"][arm]
            A["pair_acc"].append(float(c.mean())); A["pair_acc_with_held4"].append(float(c[with4].mean()))
            A["pair_acc_adjacent_levels"].append(float(c[gap == 1].mean())); A["pair_acc_gap_ge3"].append(float(c[gap >= 3].mean()))
        for arm, levels in (("reader_all", range(1, 8)), ("reader_hold4", [1, 2, 3, 5, 6, 7])):
            Xtr, ltr = rate_data(2000, rng, levels)
            net = Reader(1); fit(net, Xtr, ltr.astype(np.float32), STEPS, seed, mse1)
            o = predict(net, Xte).squeeze(-1).numpy()
            A = R["arms"][arm]
            A["rate_exact"].append(float((np.clip(np.rint(o), 1, 7) == lte).mean())); A["rate_within1"].append(float((np.abs(np.rint(o) - lte) <= 1).mean()))
            A["less_on_numbers"].append(l_acc); A["held4_mean_answer"].append(float(o[lte == 4].mean()))
            score(arm, via_less(less, o[i], o[j]))
        Xp, lp = rate_data(2000, rng)
        for arm, n in (("direct_200_pairs", 200), ("direct_2000_pairs", 2000)):
            pi, pj, py = pairs(Xp, lp, int(n * 1.2), rng); pi, pj, py = pi[:n], pj[:n], py[:n]
            net = Pair(); fit(net, np.stack([Xp[pi], Xp[pj]], 1), py, STEPS, seed, bce)
            p = (predict(net, np.stack([Xte[i], Xte[j]], 1)).squeeze(-1) > 0).numpy().astype(np.float32)
            score(arm, p)
        print(seed, {a: round(R["arms"][a]["pair_acc"][-1], 3) for a in arms}, round(time.time() - t0), flush=True)
    R["chance_pair_acc"] = 0.5
    finish(args, EID, R, "pair_acc = share of ~3000 unseen clip pairs (different levels) where the faster clip is named; chance 0.5; rate_exact = share of 2000 clips whose level is named exactly; level = rate step 1 (period 300 ms) to 7 (90 ms); 4 runs (7001-7004)")

main()
