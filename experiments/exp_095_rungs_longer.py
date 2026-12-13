"""exp-094: the lower seeing rungs, pictures needed, and whether they make counting cheaper (with a shuffled control).

    python experiments/exp_094_rungs.py register
    python experiments/exp_094_rungs.py run --out DIR --seeds 9401 [--part a|b|ab]
"""
import argparse, json, sys, time
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import DECISION_CRITERIA, Store, register_once  # noqa: E402

EXPERIMENT_ID = "exp-095-rungs-longer"

HYPOTHESIS = f"""\
CONTEXT: exp-094 taught six rungs on 24 by 24 three-plane pictures with at most 300 steps per rung and a 95% bar. In the first
run the high-or-low-contrast and edge-direction rungs were not at the bar at the end (0.72 and 0.48 on unseen pictures after
the later rungs), so the curriculum body was not fully taught and counting was not helped (0.743 after real rungs against 0.738
from scratch at 1,000 pictures; shuffled-answer control 0.686). This repeats part B only with the same pictures, order, mixed
lessons and counting test, but gives each rung up to 800 steps and a 90% bar, so that every rung is learned and kept.

HYPOTHESIS: once all six rungs really are learned and kept, a body that has learned them needs fewer counting pictures than one from
scratch, and than one that spent the same steps on shuffled answers.

PREDICTION (2 runs; counting lines, 600 steps, 1,500 unseen pictures): (1) after real rungs every rung is at least 85% right on 2,000
unseen pictures at the end. (2) At 300 counting pictures, the real-rung arm is at least 0.05 above scratch and at least 0.05 above the
shuffled arm. REFUTED if the real-rung arm is within 0.03 of scratch at both 100 and 300 counting pictures while (1) holds.

{DECISION_CRITERIA}"""


def register():
    register_once(Store("store"), experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
                  changes="new: harder rungs on counting pictures; curriculum into counting with shuffled-answer control",
                  conditions={"task_ref": "connect4@v2", "benchmark_ref": "connect4-benchmark@v1", "config": {},
                              "seed": 9501},
                  prior_art=["exp-094-rungs"], tags=["swarm-perception", "round-6"])


def run(out, seeds, part):
    ex = Store("store").experiments.get(EXPERIMENT_ID)
    if ex is None or ex.hypothesis.strip() != HYPOTHESIS.strip():
        raise SystemExit("not registered with this exact text")
    import torch, torch.nn as nn, torch.nn.functional as F
    from perception.counting import make_set, therm, decode, LocalBody, CountReader, fit, count_loss, count_acc
    from perception.rungs import RUNGS, RUNG_OUT, make_rung_set
    out.mkdir(parents=True, exist_ok=True)
    resfile = out / "exp095.jsonl"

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
                    cap = 800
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
                            if min(acc) >= 0.90:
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
    r.add_argument("--seeds", default="9501"); r.add_argument("--part", default="b")
    a = ap.parse_args()
    if a.cmd == "register":
        register()
    else:
        run(a.out, [int(x) for x in a.seeds.split(",")], a.part)
