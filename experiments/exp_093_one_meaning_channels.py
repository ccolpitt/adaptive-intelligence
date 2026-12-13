"""exp-093: one meaning, several channels: the number 3 as a number, as lines, as dots and as a pictured digit.

    python experiments/exp_093_one_meaning_channels.py register
    python experiments/exp_093_one_meaning_channels.py run --out DIR --seeds 9301
"""
import argparse, json, sys, time
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import DECISION_CRITERIA, Store, register_once  # noqa: E402

EXPERIMENT_ID = "exp-093-one-meaning-channels"

HYPOTHESIS = f"""\
CONTEXT: The project owner wants a meaning that is experienced as well as named: the number 3 given as a number, as three
lines, as three dots and as the pictured digit 3 should set the same neurons going. The page 'From skills to language' says
tokens, tasks and pictures are all patterns of activity in one space with a coordinate per hidden neuron. This tests it.
Network: four input channels, each with its own encoder that ends in 16 neurons (the number: one layer from the 7-node thermometer
code; lines, dots: a local convolutional body as in exp-091; digits: the same kind of body on a 20 by 20 grey digit of
style dot-matrix, seven-segment or slanted), then ONE shared layer H1 of 64 ReLU neurons, ONE shared layer H2 of 64 ReLU
neurons, and one shared output in the thermometer number code (answer: the number, 1 to 7). All four channels are trained
together to name the number, 3,000 pictures per picture channel, 1,500 steps. The control is four separate networks of the same
sizes (own H1 and H2 each), each trained on one channel. A neuron 'fires' on a picture when its output is above zero.

HYPOTHESIS: in the jointly trained network, the hidden neurons that the number n sets going in one channel overlap with
those it sets going in the other channels far more than with those of other numbers; in the separate networks the overlap is no
more than chance. The overlap is larger in H2 than in H1.

PREDICTION (2 runs, 100 unseen pictures per number per channel): (1) every channel names the number at least 90% right in the
jointly trained network. (2) In H2, looking at the mean activity pattern of a number in one channel and asking which number's
pattern in another channel it is most like (cosine of patterns centred over numbers), the answer is right at least 70% of the
time in the joint network (chance 14%) and at most 35% in the separate networks. (3) The share of H2 neurons that fire on a typical
picture is at least 50% (ReLU, no cost on activity), so 'which neurons fire' without centring does not separate numbers: the
Jaccard overlap of the firing sets of the number 3 across channels is within 0.15 of its overlap with other numbers. (4) H2 retrieval
accuracy is at least as high as H1. REFUTED if (2) is under 40% in the joint network.

{DECISION_CRITERIA}"""


def register():
    register_once(Store("store"), experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
                  changes="new: four-channel network with shared hidden layers; overlap measures",
                  conditions={"task_ref": "connect4@v2", "benchmark_ref": "connect4-benchmark@v1", "config": {},
                              "seed": 9301},
                  prior_art=["exp-091-count-pictures", "exp-078-digits"], tags=["swarm-perception", "round-6"])


CH = ["number", "lines", "dots", "digit"]


def run(out, seeds, steps):
    ex = Store("store").experiments.get(EXPERIMENT_ID)
    if ex is None or ex.hypothesis.strip() != HYPOTHESIS.strip():
        raise SystemExit("not registered with this exact text")
    import torch, torch.nn as nn, torch.nn.functional as F
    from perception.counting import make_set, therm, decode, LocalBody, norm3
    from perception.seeing import draw_digit, STYLES
    out.mkdir(parents=True, exist_ok=True)
    resfile = out / "exp093.jsonl"

    def log(rec):
        print(json.dumps(rec), flush=True)
        with resfile.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    def digit_set(n, rng):
        X = np.zeros((n, 1, 20, 20), np.float32); y = np.zeros(n, np.int64)
        for i in range(n):
            y[i] = int(rng.integers(1, 8)); X[i, 0] = draw_digit(int(y[i]), STYLES[int(rng.integers(3))], rng)
        return X, y

    def data(n, seed):
        rng = np.random.default_rng(seed)
        D = {}
        Xl, cl, _ = make_set(n, rng, shapes=("line",)); Xd, cd, _ = make_set(n, rng, shapes=("dot",)); Xg, yg = digit_set(n, rng)
        return {"lines": (Xl, cl), "dots": (Xd, cd), "digit": (Xg, yg)}

    class Enc(nn.Module):
        def __init__(self, kind):
            super().__init__()
            self.kind = kind
            if kind == "number":
                self.f = nn.Linear(7, 16)
            else:
                self.body = LocalBody(16, cin=1 if kind == "digit" else 3)
        def forward(self, x):
            return F.relu(self.f(x)) if self.kind == "number" else self.body(x)

    class Net(nn.Module):
        """encoders per channel; shared H1, H2, out"""
        def __init__(self, chans, share=None):
            super().__init__()
            self.enc = nn.ModuleDict({c: Enc(c) for c in chans})
            sh = share or nn.ModuleDict({"h1": nn.Linear(16, 64), "h2": nn.Linear(64, 64), "out": nn.Linear(64, 7)})
            self.sh = sh
        def forward(self, c, x, acts=False):
            e = self.enc[c](x); h1 = F.relu(self.sh["h1"](e)); h2 = F.relu(self.sh["h2"](h1)); o = self.sh["out"](h2)
            return (o, dict(enc=e, h1=h1, h2=h2)) if acts else o

    def numbers_batch(g, bs):
        v = g.integers(1, 8, bs)
        return torch.from_numpy(therm(v)), v

    def train(nets, tr, seed, steps, bs=48):
        """nets: dict channel -> Net (one shared Net for the joint arm). tr: picture data."""
        params = []
        for n in {id(n): n for n in nets.values()}.values():
            params += list(n.parameters())
        opt = torch.optim.Adam(params, lr=3e-3)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
        g = np.random.default_rng(seed)
        for net in {id(n): n for n in nets.values()}.values():
            net.train()
        for s in range(steps):
            loss = 0
            for c in CH:
                if c == "number":
                    x, v = numbers_batch(g, bs)
                    y = torch.from_numpy(therm(v))
                else:
                    X, cnt = tr[c]; idx = g.choice(len(X), bs, replace=False)
                    x = torch.from_numpy(X[idx]); y = torch.from_numpy(therm(cnt[idx]) if c != "digit" else therm(cnt[idx]))
                loss = loss + F.binary_cross_entropy_with_logits(nets[c](c, x), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        for net in {id(n): n for n in nets.values()}.values():
            net.eval()

    def collect(nets, te):
        """activations per channel per layer: dict layer -> dict channel -> (labels, acts)"""
        res = {l: {} for l in ("enc", "h1", "h2")}
        acc = {}
        with torch.no_grad():
            for c in CH:
                if c == "number":
                    v = np.repeat(np.arange(1, 8), 100)
                    x = torch.from_numpy(therm(v))
                else:
                    X, v = te[c]; x = torch.from_numpy(X)
                o, a = nets[c](c, x, acts=True)
                acc[c] = float((decode(o).numpy() == v).mean())
                for l in res:
                    res[l][c] = (v, a[l].numpy())
        return res, acc

    def jacc(a, b):
        u = (a | b).sum()
        return float((a & b).sum() / u) if u else 0.0

    def analyse(res, kpick=8):
        out = {}
        for l, per in res.items():
            N = next(iter(per.values()))[1].shape[1]
            M = {c: np.stack([per[c][1][per[c][0] == n].mean(0) for n in range(1, 8)]) for c in CH}     # (7, N)
            P = {c: M[c] - M[c].mean(0, keepdims=True) for c in CH}
            F_ = {c: np.stack([(per[c][1][per[c][0] == n] > 0).mean(0) >= 0.5 for n in range(1, 8)]) for c in CH}
            share = float(np.mean([F_[c].mean() for c in CH]))
            share3 = float(np.mean([F_[c][2].mean() for c in CH]))
            # selective set: top-k neurons by centred mean activity
            Sel = {}
            for c in CH:
                sets = np.zeros((7, N), bool)
                for n in range(7):
                    sets[n, np.argsort(-P[c][n])[:kpick]] = True
                Sel[c] = sets
            ret, same_cos, diff_cos, js_same, js_diff, jf_same, jf_diff, jf_adj = [], [], [], [], [], [], [], []
            ret3 = []
            for i in range(4):
                for j in range(4):
                    if i == j:
                        continue
                    ci, cj = CH[i], CH[j]
                    A, B = P[ci], P[cj]
                    cos = (A @ B.T) / (np.linalg.norm(A, axis=1)[:, None] * np.linalg.norm(B, axis=1)[None] + 1e-9)
                    ret.append(float((cos.argmax(1) == np.arange(7)).mean())); ret3.append(float(cos[2].argmax() == 2))
                    same_cos.append(float(np.diag(cos).mean())); diff_cos.append(float((cos.sum() - np.trace(cos)) / 42))
                    for n in range(7):
                        for m in range(7):
                            js = jacc(Sel[ci][n], Sel[cj][m]); jf = jacc(F_[ci][n], F_[cj][m])
                            if n == m:
                                js_same.append(js); jf_same.append(jf)
                            else:
                                js_diff.append(js)
                                jf_diff.append(jf)
                                if abs(n - m) == 1:
                                    jf_adj.append(jf)
            inter = float(np.mean([(Sel["number"][n] & Sel["lines"][n] & Sel["dots"][n] & Sel["digit"][n]).sum() for n in range(7)]))
            out[l] = dict(n_neurons=int(N), share_firing=share, share_firing_for_3=share3, retrieval=float(np.mean(ret)),
                          retrieval_for_3=float(np.mean(ret3)), cos_same=float(np.mean(same_cos)), cos_diff=float(np.mean(diff_cos)),
                          sel_jaccard_same=float(np.mean(js_same)), sel_jaccard_diff=float(np.mean(js_diff)),
                          sel_jaccard_chance=kpick / (2 * N - kpick), fire_jaccard_same=float(np.mean(jf_same)),
                          fire_jaccard_diff=float(np.mean(jf_diff)), fire_jaccard_adjacent=float(np.mean(jf_adj)),
                          sel_in_all_four=inter, sel_in_all_four_chance=kpick * (kpick / N) ** 3)
        return out

    for seed in seeds:
        tr = data(3000, seed * 3 + 1)
        r = np.random.default_rng(seed * 3 + 2)
        Xl = []; Xd = []; Xg = []; yy = []
        for n in range(1, 8):
            a, _, _ = make_set(100, r, counts=[n], shapes=("line",)); b, _, _ = make_set(100, r, counts=[n], shapes=("dot",))
            g_ = np.zeros((100, 1, 20, 20), np.float32)
            for i in range(100):
                g_[i, 0] = draw_digit(n, STYLES[int(r.integers(3))], r)
            Xl.append(a); Xd.append(b); Xg.append(g_); yy.append(np.full(100, n))
        yy = np.concatenate(yy)
        te = {"lines": (np.concatenate(Xl), yy), "dots": (np.concatenate(Xd), yy), "digit": (np.concatenate(Xg), yy)}
        for arm in ("joint (shared H1, H2, output)", "separate networks (control)"):
            torch.manual_seed(seed)
            t0 = time.time()
            if arm.startswith("joint"):
                net = Net(CH); nets = {c: net for c in CH}
            else:
                nets = {c: Net([c]) for c in CH}
            train(nets, tr, seed, steps)
            res, acc = collect(nets, te)
            an = analyse(res)
            log(dict(seed=seed, arm=arm, accuracy=acc, analysis=an, train_s=time.time() - t0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    r = sub.add_parser("run"); r.add_argument("--out", type=Path, required=True)
    r.add_argument("--seeds", default="9301"); r.add_argument("--steps", type=int, default=1500)
    a = ap.parse_args()
    if a.cmd == "register":
        register()
    else:
        run(a.out, [int(x) for x in a.seeds.split(",")], a.steps)
