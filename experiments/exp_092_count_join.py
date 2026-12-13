"""exp-092: a counting reader in front of a number head that already knows equal, less-than and add.

    python experiments/exp_092_count_join.py register
    python experiments/exp_092_count_join.py run --out DIR --seeds 9201
"""
import argparse, copy, json, sys, time
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import DECISION_CRITERIA, Store, register_once  # noqa: E402

EXPERIMENT_ID = "exp-092-count-join"

HYPOTHESIS = f"""\
CONTEXT: In round five (exp-078) a digit reader joined to a head that knew 'equal' and 'first less than second' on symbols
answered 98.4% of pictured digit pairs with no pair labels. Here the pictures are the counting pictures of exp-091
(1 to 7 lines, 24 by 24 pixels, three colour planes; two pictures side by side), the reader names the count in the task
ladder's thermometer code, and the number-side head takes two such codes (as probabilities) and answers three tasks:
'equal', 'first less than second', and 'add' (the sum, 2 to 14, in a 14-node thermometer code). The number-side head is
trained on number codes alone, on 43 of the 49 pairs (the pairs (3,5), (5,3), (2,6), (6,2), (1,7) and (4,4) are held back from it),
with codes blurred the way a reader's output is. 'Which picture has more lines' is the 'less than' task read the other way round.

HYPOTHESIS: a counting reader joined to a number head that already knows the three tasks answers pictured pairs with no
labelled pairs, about as well as the reader's own exact accuracy allows, while a fresh head on the same reader, and a body
taught from pair labels alone, need many labelled pairs.

PREDICTION (2 runs; 2,000 unseen picture pairs, 30% equal; the reader is trained on 3,000 line pictures, 2,000 steps): with 0
labelled pairs the joined network gets (1) at least 0.85 on 'less than', (2) at least 0.78 on 'equal', (3) at least 0.65
on 'add' (exact sum), and (4) on the 6 pairs held back from the number head no more than 0.10 lower than on the others on 'less
than'. The fresh-head network is under 0.80 on 'less than' with 100 labelled pairs, and the body taught from pair labels alone
is under 0.80 on 'less than' at 1,000 labelled pairs. REFUTED if the joined network with 0 pairs is under 0.75 on 'less than'.

{DECISION_CRITERIA}"""

HELD = [(3, 5), (5, 3), (2, 6), (6, 2), (1, 7), (4, 4)]


def register():
    register_once(Store("store"), experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
                  changes="new: counting reader joined to a number head (equal, less, add)",
                  conditions={"task_ref": "connect4@v2", "benchmark_ref": "connect4-benchmark@v1", "config": {},
                              "seed": 9201},
                  prior_art=["exp-078-digits", "exp-091-count-pictures"], tags=["swarm-perception", "round-6"])


def run(out, seeds, steps_pairs):
    ex = Store("store").experiments.get(EXPERIMENT_ID)
    if ex is None or ex.hypothesis.strip() != HYPOTHESIS.strip():
        raise SystemExit("not registered with this exact text")
    import torch, torch.nn as nn, torch.nn.functional as F
    from perception.counting import make_set, therm, CountReader, LocalBody, fit, count_loss, make_picture, S, S as _S
    out.mkdir(parents=True, exist_ok=True)
    resfile = out / "exp092.jsonl"

    def log(rec):
        print(json.dumps(rec), flush=True)
        with resfile.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    def pairs_data(n, rng, allow_held=True):
        a = rng.integers(1, 8, n); b = rng.integers(1, 8, n)
        b = np.where(rng.random(n) < 0.3, a, b)
        X = np.zeros((n, 3, S, 2 * S), np.float32)
        for i in range(n):
            for half, k in ((0, a[i]), (1, b[i])):
                while True:
                    p, _ = make_picture(rng, int(k), ("line",))
                    if p is not None:
                        break
                X[i, :, :, half * S:(half + 1) * S] = p
        T = np.concatenate([np.stack([a == b, a < b], 1).astype(np.float32), (np.arange(1, 15)[None] <= (a + b)[:, None]).astype(np.float32)], 1)
        return X, a, b, T

    class NumHead(nn.Module):
        """two thermometer codes (7 + 7) -> equal, less, 14-node sum code"""
        def __init__(self, hidden=96):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(14, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 16))
        def forward(self, pa, pb):
            return self.net(torch.cat([pa, pb], 1))

    class Joined(nn.Module):
        def __init__(self, reader, head):
            super().__init__(); self.reader, self.head = reader, head
        def forward(self, x):
            return self.head(torch.sigmoid(self.reader(x[:, :, :, :S])), torch.sigmoid(self.reader(x[:, :, :, S:])))

    class Alone(nn.Module):
        def __init__(self, ch=16, hidden=96):
            super().__init__(); self.body = LocalBody(ch)
            self.head = nn.Sequential(nn.Linear(2 * ch, hidden), nn.ReLU(), nn.Linear(hidden, 16))
        def forward(self, x):
            return self.head(torch.cat([self.body(x[:, :, :, :S]), self.body(x[:, :, :, S:])], 1))

    def pair_loss(o, t):
        return F.binary_cross_entropy_with_logits(o, t)

    def pair_eval(net, X, a, b):
        net.eval()
        with torch.no_grad():
            lg = torch.cat([net(torch.from_numpy(X[i:i + 400])) for i in range(0, len(X), 400)])
        eq = (lg[:, 0] > 0).numpy() == (a == b); lt = (lg[:, 1] > 0).numpy() == (a < b)
        sm = (lg[:, 2:] > 0).sum(1).numpy() == (a + b)
        held = np.array([(int(x), int(y)) in HELD for x, y in zip(a, b)])
        return dict(equal=float(eq.mean()), less=float(lt.mean()), add=float(sm.mean()),
                    less_held=float(lt[held].mean()) if held.any() else None, less_seen=float(lt[~held].mean()),
                    add_held=float(sm[held].mean()) if held.any() else None, add_seen=float(sm[~held].mean()),
                    equal_held=float(eq[held].mean()) if held.any() else None, n_held=int(held.sum()))

    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        # the reader: counts of lines, 3,000 pictures
        X, c, _ = make_set(3000, np.random.default_rng(seed * 7 + 1))
        reader = CountReader()
        t0 = time.time()
        fit(reader, X, therm(c), 2000, seed, count_loss, lr=3e-3)
        Xt, ct, _ = make_set(1500, np.random.default_rng(seed + 31))
        from perception.counting import count_acc
        log(dict(seed=seed, kind="reader", exact=count_acc(reader, Xt, ct)[0], train_s=time.time() - t0))
        # the number head, on number codes alone (43 pairs), with blurred codes
        g = np.random.default_rng(seed + 5)
        allp = [(a, b) for a in range(1, 8) for b in range(1, 8) if (a, b) not in HELD]
        head = NumHead(); opt = torch.optim.Adam(head.parameters(), lr=3e-3)
        for _ in range(2000):
            sel = [allp[i] for i in g.integers(0, len(allp), 128)]
            a = np.array([p[0] for p in sel]); b = np.array([p[1] for p in sel])
            def blur(v):
                e = torch.from_numpy(g.uniform(0, 0.3, (128, 1)).astype(np.float32))
                return (1 - e) * torch.from_numpy(therm(v)) + e * torch.sigmoid(torch.from_numpy(g.normal(0, 1, (128, 7)).astype(np.float32)))
            T = torch.from_numpy(np.concatenate([np.stack([a == b, a < b], 1).astype(np.float32),
                                                 (np.arange(1, 15)[None] <= (a + b)[:, None]).astype(np.float32)], 1))
            loss = pair_loss(head(blur(a), blur(b)), T)
            opt.zero_grad(); loss.backward(); opt.step()
        head.eval()
        # head alone, on clean codes, all 49 pairs and the 6 held
        aa = np.array([p[0] for p in HELD]); bb = np.array([p[1] for p in HELD])
        with torch.no_grad():
            lg = head(torch.from_numpy(therm(aa)), torch.from_numpy(therm(bb)))
        log(dict(seed=seed, kind="number head on the 6 held-back pairs (clean codes)",
                 equal=float(((lg[:, 0] > 0).numpy() == (aa == bb)).mean()), less=float(((lg[:, 1] > 0).numpy() == (aa < bb)).mean()),
                 add=float(((lg[:, 2:] > 0).sum(1).numpy() == (aa + bb)).mean())))
        Xp, ap_, bp_, _ = pairs_data(2000, np.random.default_rng(seed + 99))
        cm = {"equal": float((ap_ != bp_).mean()), "less": float((ap_ >= bp_).mean())}
        log(dict(seed=seed, kind="baselines on test pairs", always_no_equal=cm["equal"], always_no_less=cm["less"],
                 commonest_sum=float((ap_ + bp_ == np.bincount(ap_ + bp_).argmax()).mean())))
        for n in (0, 10, 100, 1000):
            if n:
                Xn, an, bn, Tn = pairs_data(n, np.random.default_rng(seed * 10 + 3))
            for arm in ("joined", "reader + fresh head", "body from random, pair labels only"):
                if n == 0 and arm.startswith("body"):
                    continue
                torch.manual_seed(seed + 1)
                if arm == "joined":
                    net = Joined(copy.deepcopy(reader), copy.deepcopy(head)); lr = 1e-3
                elif arm.startswith("reader"):
                    net = Joined(copy.deepcopy(reader), NumHead()); lr = 2e-3
                else:
                    net = Alone(); lr = 2e-3
                t0 = time.time()
                if n:
                    fit(net, Xn, Tn, steps_pairs, seed, pair_loss, lr=lr, bs=48)
                rec = dict(seed=seed, kind="pairs", n_pairs=n, arm=arm, train_s=time.time() - t0)
                rec.update(pair_eval(net, Xp, ap_, bp_))
                log(rec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    r = sub.add_parser("run"); r.add_argument("--out", type=Path, required=True)
    r.add_argument("--seeds", default="9201"); r.add_argument("--steps", type=int, default=500)
    a = ap.parse_args()
    if a.cmd == "register":
        register()
    else:
        run(a.out, [int(x) for x in a.seeds.split(",")], a.steps)
