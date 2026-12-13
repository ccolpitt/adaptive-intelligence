"""exp-094: the lower seeing rungs, pictures needed, and whether they make counting cheaper (with a shuffled control).

    python experiments/exp_094_rungs.py register
    python experiments/exp_094_rungs.py run --out DIR --seeds 9401 [--part a|b|ab]
"""
import argparse, json, sys, time
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import DECISION_CRITERIA, Store, register_once  # noqa: E402

EXPERIMENT_ID = "exp-094-rungs"

HYPOTHESIS = f"""\
CONTEXT: Round five (exp-076) taught four easy 12 by 12 patch tasks and found board reading no cheaper (35% against 52% at 10
pictures). The tasks may have been too easy to carry anything. Here the rungs are harder and live on the same 24 by 24, three
colour plane pictures as counting (exp-091), with 1 to 4 objects of mixed shape, random hue, contrast and noise up to 0.1:
(1) are the objects lighter or darker than the background (contrast down to 0.12); (2) high contrast (0.45 to 0.7) or low (0.15
to 0.3); (3) edge direction among five (none, vertical, horizontal, two diagonals) with a hue and contrast 0.2 to 0.7; (4) shape of the
objects (line, dot, square; all objects of one picture share a shape); (5) hue of the objects (grey, red, green, blue); (6) shape and
hue together (12 ways). The body is the local counting body of exp-091 with a small head per rung.

PART A. Pictures needed: each rung learned alone from 30, 100, 300 and 1,000 pictures (250 steps up to 300 pictures, 400 at 1,000).
PART B. The six rungs are taught in the order above, each until every rung so far is at least 95% right on 1,000 unseen pictures
(tested every 50 steps, at most 300 steps per rung), with mixed lessons (each step trains the new rung and the two earlier rungs doing
worst), weights open. The body is then used to learn counting lines (exp-091 pictures) from 100, 300 and 1,000 pictures with a fresh
head, 600 steps, weights open, no more rung lessons. Arms: (i) from scratch, (ii) after real rungs, (iii) after the same number of
steps on rungs with shuffled answers (every rung's labels randomly permuted, so no rung can be learned).

HYPOTHESIS: the harder rungs are learned from fewer than 1,000 pictures each, and a body that learned them first needs fewer
counting pictures than one from scratch, by more than the shuffled-answer control.

PREDICTION (2 runs, 2,000 unseen pictures per test): (A) every rung except 'shape and colour' reaches 95% by 1,000 pictures; light or dark
and colour need at most 300 pictures; edge direction needs at least 100. (B) after real rungs, exact counting accuracy at 300
pictures is at least 0.08 above scratch AND at least 0.05 above the shuffled-answer arm. REFUTED if the real-rung arm is within 0.03
of scratch or below it at both 100 and 300 pictures (round five's finding repeated).

{DECISION_CRITERIA}"""


def register():
    register_once(Store("store"), experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
                  changes="new: harder rungs on counting pictures; curriculum into counting with shuffled-answer control",
                  conditions={"task_ref": "connect4@v2", "benchmark_ref": "connect4-benchmark@v1", "config": {},
                              "seed": 9401},
                  prior_art=["exp-076-seeing-curriculum", "exp-091-count-pictures"], tags=["swarm-perception", "round-6"])


def run(out, seeds, part):
    ex = Store("store").experiments.get(EXPERIMENT_ID)
    if ex is None or ex.hypothesis.strip() != HYPOTHESIS.strip():
        raise SystemExit("not registered with this exact text")
    import torch, torch.nn as nn, torch.nn.functional as F
    from perception.counting import make_set, therm, decode, LocalBody, CountReader, fit, count_loss, count_acc
    from perception.rungs import RUNGS, RUNG_OUT, make_rung_set
    out.mkdir(parents=True, exist_ok=True)
    resfile = out / "exp094.jsonl"

    def log(rec):
        print(json.dumps(rec), flush=True)
        with resfile.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    class Heads(nn.Module):
        def __init__(self, ch=16, hidden=64):
            super().__init__()
            self.h = nn.ModuleDict({str(i): nn.Sequential(nn.Linear(ch, hidden), nn.ReLU(), nn.Linear(hidden, RUNG_OUT[r]))
                                    for i, r in enumerate(RUNGS)})

    def rung_acc(body, heads, i, X, y):
        body.eval(); heads.eval()
        with torch.no_grad():
            pred = torch.cat([heads.h[str(i)](body(torch.from_numpy(X[j:j + 500]))).argmax(1) for j in range(0, len(X), 500)]).numpy()
        body.train(); heads.train()
        return float((pred == y).mean())

    for seed in seeds:
        rng = np.random.default_rng(seed)
        test = {r: make_rung_set(r, 2000, np.random.default_rng(seed + 11 + k)) for k, r in enumerate(RUNGS)}
        if "a" in part:
            for i, r in enumerate(RUNGS):
                for n in (30, 100, 300, 1000):
                    X, y = make_rung_set(r, n, np.random.default_rng(seed * 5 + n + i))
                    torch.manual_seed(seed)
                    body = LocalBody(); heads = Heads()
                    steps = 250 if n <= 300 else 400
                    opt = torch.optim.Adam(list(body.parameters()) + list(heads.parameters()), lr=3e-3)
                    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
                    g = np.random.default_rng(seed)
                    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
                    for s in range(steps):
                        idx = torch.from_numpy(g.choice(n, min(64, n), replace=False))
                        loss = F.cross_entropy(heads.h[str(i)](body(Xt[idx])), yt[idx])
                        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                    log(dict(seed=seed, part="A", rung=r, n=n, acc=rung_acc(body, heads, i, *test[r]), chance=float(np.bincount(test[r][1]).max() / 2000)))
        if "b" not in part:
            continue
        pool = {r: make_rung_set(r, 6000, np.random.default_rng(seed * 3 + 7 + k)) for k, r in enumerate(RUNGS)}
        small = {r: tuple(a[:600] for a in test[r]) for r in RUNGS}
        Xc, cc, _ = make_set(1500, np.random.default_rng(seed + 31))
        real_steps = None
        for arm in ("scratch", "real rungs", "shuffled rungs"):
            torch.manual_seed(seed)
            body = LocalBody()
            info = {}
            if arm != "scratch":
                heads = Heads()
                opt = torch.optim.Adam(list(body.parameters()) + list(heads.parameters()), lr=3e-3)
                g = np.random.default_rng(seed + 2)
                data = {r: (pool[r][0], pool[r][1] if arm == "real rungs" else g.permutation(pool[r][1])) for r in RUNGS}
                total = 0; used = []
                for k, r in enumerate(RUNGS):
                    worst = list(range(k))[:2]
                    cap = 300
                    if arm == "shuffled rungs":
                        cap = real_steps[k]
                    for step in range(1, cap + 1):
                        if k and step % 10 == 1:
                            acc = {j: rung_acc(body, heads, j, small[RUNGS[j]][0][:300], small[RUNGS[j]][1][:300]) for j in range(k)}
                            worst = sorted(acc, key=acc.get)[:2]
                        loss = 0
                        for j in [k] + worst:
                            idx = torch.from_numpy(g.integers(0, 6000, 64))
                            loss = loss + F.cross_entropy(heads.h[str(j)](body(torch.from_numpy(data[RUNGS[j]][0][idx.numpy()]))),
                                                          torch.from_numpy(data[RUNGS[j]][1][idx.numpy()]))
                        opt.zero_grad(); loss.backward(); opt.step()
                        if arm == "real rungs" and step % 50 == 0:
                            acc = [rung_acc(body, heads, j, *small[RUNGS[j]]) for j in range(k + 1)]
                            if min(acc) >= 0.95:
                                break
                    used.append(step); total += step
                if arm == "real rungs":
                    real_steps = used
                info = dict(rung_steps=used, rung_acc=[rung_acc(body, heads, j, *test[RUNGS[j]]) for j in range(6)])
                log(dict(seed=seed, part="B", arm=arm, kind="rungs taught", **info))
            for n in (100, 300, 1000):
                X, c, _ = make_set(n, np.random.default_rng(seed * 7 + n))
                import copy
                net = CountReader(body=copy.deepcopy(body)); torch.manual_seed(seed + 5)
                net.head.apply(lambda m: m.reset_parameters() if hasattr(m, "reset_parameters") else None)
                tr = fit(net, X, therm(c), 600, seed, count_loss, lr=3e-3, log_every=200, evalfn=lambda m: count_acc(m, Xc, cc))
                log(dict(seed=seed, part="B", arm=arm, kind="counting", n=n, exact=tr[-1][1][0], within1=tr[-1][1][1],
                         trace=[(s, a[0]) for s, a in tr]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    r = sub.add_parser("run"); r.add_argument("--out", type=Path, required=True)
    r.add_argument("--seeds", default="9401"); r.add_argument("--part", default="ab")
    a = ap.parse_args()
    if a.cmd == "register":
        register()
    else:
        run(a.out, [int(x) for x in a.seeds.split(",")], a.part)
