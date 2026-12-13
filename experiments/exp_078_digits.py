"""exp-078: written digits, and numbers from pictures.

    python experiments/exp_078_digits.py register
    python experiments/exp_078_digits.py run --out DIR [--seeds 3]
"""
import argparse, copy, json, sys, time
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import DECISION_CRITERIA, Store, register_once  # noqa: E402

EXPERIMENT_ID = "exp-078-digits"

HYPOTHESIS = f"""\
CONTEXT: The next seeing rung: the picture of a 7 means the number 7. Digits 0 to 9 are drawn by code in three
styles (5 by 7 dot-matrix, seven-segment, slanted dot-matrix), 10 to 16 pixels tall, anywhere in a 20 by 20 pixel
patch, ink dark on light or light on dark, noise up to 0.05. No outside data. Two questions. (A) Does a body that
has been taught the four earlier seeing tasks (edge, edge direction, disc, disc tone; exp-076) need fewer digit
pictures to name digits than the same body from random weights? (B) Given a reader of digits, does knowing 'less
than' and 'equal' on symbols reduce the number of labelled picture pairs needed for the same tasks on two
pictured digits (left and right 20 by 20 patches)?

HYPOTHESIS: (A) the taught body names digits from fewer pictures than a random body. (B) A digit reader joined
to a symbol-side head already trained on 'equal' and 'first less than second' answers pictured pairs almost
without pair labels, while the same reader joined to a fresh head, and a body learning only from pair labels,
need many.

PREDICTION (3 runs; 2,000 held-out digit pictures and 2,000 held-out digit-picture pairs; 400 training steps):
(A) at 100 digit pictures the taught body is at least 0.05 higher in digit accuracy than the random body.
(B) with 0 labelled pairs the joined network gets at least 0.90 on 'less than'; the fresh-head network
needs at least 300 labelled pairs to reach 0.90, and the body learning from pair labels alone does not reach
0.90 at 1,000 pairs. REFUTED if the joined network with 0 pairs is under 0.85 or if the fresh-head network
reaches 0.90 with 30 pairs.

{DECISION_CRITERIA}"""


def register():
    register_once(Store("store"), experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
                  changes="new: hand-drawn digits, digit reader, joined number tasks",
                  conditions={"task_ref": "connect4@v2", "benchmark_ref": "connect4-benchmark@v1", "config": {},
                              "seed": 7801},
                  prior_art=["exp-076-seeing-curriculum"], tags=["swarm-perception", "round-5"])


def run(out, nseeds, steps):
    ex = Store("store").experiments.get(EXPERIMENT_ID)
    if ex is None or ex.hypothesis.strip() != HYPOTHESIS.strip():
        raise SystemExit("not registered with this exact text")
    import torch, torch.nn as nn, torch.nn.functional as F
    from perception.seeing import (DigitReader, digit_data, teach_patch_tasks, STYLES, draw_digit, DIG)
    out.mkdir(parents=True, exist_ok=True)
    resfile = out / "exp078.jsonl"

    def log(rec):
        print(json.dumps(rec), flush=True)
        with resfile.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    def pair_data(n, rng):
        """n pairs of digits (a,b): 30% equal, the rest random; two pictures side by side (n,1,20,40)."""
        a = rng.integers(0, 10, n); b = rng.integers(0, 10, n)
        eq = rng.random(n) < 0.3
        b = np.where(eq, a, b)
        X = np.zeros((n, 1, DIG, 2 * DIG), np.float32)
        for i in range(n):
            X[i, 0, :, :DIG] = draw_digit(int(a[i]), STYLES[int(rng.integers(3))], rng)
            X[i, 0, :, DIG:] = draw_digit(int(b[i]), STYLES[int(rng.integers(3))], rng)
        return X, a, b, np.stack([(a == b), (a < b)], 1).astype(np.float32)

    class SymHead(nn.Module):
        """two 10-way distributions -> logits for (equal, first less than second)"""
        def __init__(self, hidden=64):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(20, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2))
        def forward(self, pa, pb):
            return self.net(torch.cat([pa, pb], 1))

    class Joined(nn.Module):
        def __init__(self, reader, head):
            super().__init__(); self.reader, self.head = reader, head
        def forward(self, x):
            pa = F.softmax(self.reader(x[:, :, :, :DIG]), 1); pb = F.softmax(self.reader(x[:, :, :, DIG:]), 1)
            return self.head(pa, pb)

    class Alone(nn.Module):
        """same body (random start), features of each half pooled and joined, a head of the same size"""
        def __init__(self, reader, ch=16, hidden=64):
            super().__init__(); self.reader = reader
            self.head = nn.Sequential(nn.Linear(4 * ch, hidden), nn.ReLU(), nn.Linear(hidden, 2))
        def forward(self, x):
            from perception.canvas import norm_image
            fs = []
            for half in (x[:, :, :, :DIG], x[:, :, :, DIG:]):
                f = self.reader.body(norm_image(half))
                fs.append(torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1))
            return self.head(torch.cat(fs, 1))

    def train_digits(body_init, X, y, seed, steps):
        torch.manual_seed(seed)
        net = DigitReader()
        if body_init is not None:
            net.body.load_state_dict(copy.deepcopy(body_init.state_dict()))
        opt = torch.optim.Adam(net.parameters(), lr=2e-3)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
        g = np.random.default_rng(seed)
        Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
        net.train()
        for _ in range(steps):
            idx = torch.from_numpy(g.choice(len(Xt), min(64, len(Xt)), replace=False))
            loss = F.cross_entropy(net(Xt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval()
        return net

    def digit_acc(net, X, y, st):
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(torch.from_numpy(X[i:i + 500])).argmax(1) for i in range(0, len(X), 500)]).numpy()
        return float((pred == y).mean()), [float((pred == y)[st == k].mean()) for k in range(3)]

    def pair_acc(net, X, T):
        net.eval()
        with torch.no_grad():
            lg = torch.cat([net(torch.from_numpy(X[i:i + 500])) for i in range(0, len(X), 500)])
        ok = ((lg > 0).float().numpy() == T)
        return float(ok[:, 0].mean()), float(ok[:, 1].mean())

    def fit_pairs(net, X, T, seed, steps, lr=2e-3, train_params=None):
        opt = torch.optim.Adam(train_params if train_params is not None else net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
        g = np.random.default_rng(seed)
        Xt, Tt = torch.from_numpy(X), torch.from_numpy(T)
        net.train()
        for _ in range(steps):
            idx = torch.from_numpy(g.choice(len(Xt), min(64, len(Xt)), replace=False))
            loss = F.binary_cross_entropy_with_logits(net(Xt[idx]), Tt[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval()

    for seed in range(7801, 7801 + nseeds):
        rng = np.random.default_rng(seed)
        taught, _, steps_used, patch_acc, _, _ = teach_patch_tasks(seed, 0.99)
        log(dict(seed=seed, kind="patch-tasks taught", steps=steps_used, acc=patch_acc))
        Xte, yte, ste = digit_data(2000, np.random.default_rng(seed + 77))
        # ---- (A) digit pictures needed
        full = None
        for n in (10, 30, 100, 300, 1000, 3000):
            X, y, st = digit_data(n, np.random.default_rng(seed * 10 + 1))
            for arm, init in (("scratch", None), ("taught", taught.body)):
                net = train_digits(init, X, y, seed, steps)
                acc, per_style = digit_acc(net, Xte, yte, ste)
                log(dict(seed=seed, kind="digits", size=n, arm=arm, test_acc=acc, per_style=per_style))
                if n == 1000 and arm == "scratch":
                    full = net
        # ---- (B) numbers from pictured digits. Symbol side: equal and less-than on distributions of digits.
        torch.manual_seed(seed)
        sym = SymHead()
        opt = torch.optim.Adam(sym.parameters(), lr=3e-3)
        g = np.random.default_rng(seed + 5)
        for _ in range(1500):
            a = g.integers(0, 10, 128); b = g.integers(0, 10, 128)
            pa = torch.eye(10)[a]; pb = torch.eye(10)[b]
            e = torch.from_numpy(g.uniform(0, 0.3, (128, 1)).astype(np.float32))      # smooth like a reader's output
            pa = (1 - e) * pa + e * torch.softmax(torch.from_numpy(g.normal(0, 1, (128, 10)).astype(np.float32)), 1)
            pb = (1 - e) * pb + e * torch.softmax(torch.from_numpy(g.normal(0, 1, (128, 10)).astype(np.float32)), 1)
            T = torch.from_numpy(np.stack([(a == b), (a < b)], 1).astype(np.float32))
            loss = F.binary_cross_entropy_with_logits(sym(pa, pb), T)
            opt.zero_grad(); loss.backward(); opt.step()
        sym.eval()
        aa, bb = np.meshgrid(np.arange(10), np.arange(10)); aa, bb = aa.ravel(), bb.ravel()
        with torch.no_grad():
            lg = sym(torch.eye(10)[aa], torch.eye(10)[bb])
        T = np.stack([(aa == bb), (aa < bb)], 1)
        log(dict(seed=seed, kind="symbol head", acc_all_100_pairs=float(((lg > 0).numpy() == T).mean())))
        Xp, ap_, bp_, Tp = pair_data(2000, np.random.default_rng(seed + 99))
        for n in (0, 10, 30, 100, 300, 1000):
            if n:
                Xn, _, _, Tn = pair_data(n, np.random.default_rng(seed * 10 + 3))
            for arm in ("joined (reader + head that knows less-than)", "reader + fresh head", "body from random, pair labels only",
                        "body taught on patch tasks, pair labels only"):
                if n == 0 and not arm.startswith("joined") and not arm.startswith("reader"):
                    continue
                torch.manual_seed(seed)
                if arm.startswith("joined"):
                    net = Joined(copy.deepcopy(full), copy.deepcopy(sym))
                elif arm.startswith("reader"):
                    torch.manual_seed(seed + 1)
                    net = Joined(copy.deepcopy(full), SymHead())
                elif "random" in arm:
                    net = Alone(DigitReader())
                else:
                    r = DigitReader(); r.body.load_state_dict(copy.deepcopy(taught.body.state_dict()))
                    net = Alone(r)
                if n:
                    fit_pairs(net, Xn, Tn, seed, steps, lr=1e-3 if arm.startswith("joined") else 2e-3)
                net.eval()
                eq, lt = pair_acc(net, Xp, Tp)
                log(dict(seed=seed, kind="pairs", n_pairs=n, arm=arm, acc_equal=eq, acc_less=lt))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    r = sub.add_parser("run"); r.add_argument("--out", type=Path, required=True)
    r.add_argument("--seeds", type=int, default=3); r.add_argument("--steps", type=int, default=400)
    a = ap.parse_args()
    if a.cmd == "register":
        register()
    else:
        run(a.out, a.seeds, a.steps)
