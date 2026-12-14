"""Experiments of agent nohands, round eleven. Usage: nh_exp.py EXP SEEDS   (EXP: e1 | e2 | e3 | e4). Resumable; rows in rows_EXP.json.
Core 7 only (start through t.sh). Every run is the SAME program (onenet.Learner); a separate network is the same learner with one task,
no instruction and no gates ('every trick': grown from small, same growth, same final removal)."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onenet import *
from nh_tasks import *
HERE = os.path.dirname(os.path.abspath(__file__))
SCR = os.environ.get("KIROCREW_SCRATCH", "/tmp")
BASE = dict(prune=True, prune_every=4)          # tuned once on seed 100 (see notes.md), never per task


def n_params(net): return sum(p.numel() for p in net.parameters())


def sep_run(tasks, D, nout, seed, hp, full=False):
    """one learner per task. returns totals and the nets"""
    tot = dict(ledger=0.0, seconds=0.0, H=0, params=0, ok=True, steps=0); nets = []; views = []
    for i, t in enumerate(tasks):
        v, d, no = (dict(t, slot=0, cols=list(range(D))), D, nout) if full else separate_view(t, D, nout)
        L = Learner([v], d, 0, no, seed * 100 + i, dict(hp, prune=False, remove_idle=False), use_gate=False)
        r = L.run(); L.prune([v]) if hp.get("prune") else None
        tot["ledger"] += L.ledger["train"] + L.ledger["test"]; tot["seconds"] += r["seconds"]; tot["H"] += L.net.H; tot["params"] += n_params(L.net)
        tot["ok"] &= r["all_ok"]; tot["steps"] += r["steps"]; nets.append(L.net); views.append(v)
    return tot, nets, views


def bench(fn, reps):
    fn(); t0 = time.perf_counter()
    for _ in range(reps): fn()
    return (time.perf_counter() - t0) / reps


def timings(net, tasks, nets, views, rep=3000):
    """measured seconds to answer every question of every task: shared net with skipping, shared net without skipping, separate nets.
    Also with each task's questions repeated to 4096 rows (bigger batch, less call overhead)."""
    out = {}
    for tag, mult in (("small", 1), ("big", None)):
        def prep(t):
            x = t["x"]; k = 1 if mult else max(1, 4096 // len(x)); return x.repeat(k, 1), k
        prepared = [prep(t) for t in tasks]; ins = [onehot(t["slot"], net.K, len(p[0])) for t, p in zip(tasks, prepared)]
        reps = 20 if tag == "small" else 3
        def f_skip():
            with torch.no_grad():
                for (x, k), ii in zip(prepared, ins): net(x, ii)
        def f_full():
            with torch.no_grad():
                for (x, k), ii in zip(prepared, ins): net.forward_full(x, ii)
        def f_sep():
            with torch.no_grad():
                for n, v in zip(nets, views):
                    x = v["x"].repeat(prepared[views.index(v)][1], 1); n(x)
        nq = sum(len(p[0]) for p in prepared)
        out[tag] = dict(skip=bench(f_skip, reps * 10) / nq, full=bench(f_full, reps * 10) / nq, sep=bench(f_sep, reps * 10) / nq)
    return out


def e1(seed, hp, lam=0.0, n=32, family="random"):
    tasks, D, nout = truth_tasks(family, n, seed)
    L = Learner(tasks, D, len(tasks), nout, seed, dict(hp, lam=lam)); r = L.run(); net = L.net
    sep, nets, views = sep_run(tasks, D, nout, seed, hp); sepf, _, _ = sep_run(tasks, D, nout, seed, hp, full=True)
    costs = [answer_cost(net, t) for t in tasks]; sc = [(v["x"].shape[1] + 1) * n_.H + (n_.H + 1) * v["y"].shape[1] for n_, v in zip(nets, views)]
    row = dict(all_ok=r["all_ok"], H=net.H, ledger=r["ledger"], seconds=r["seconds"], params=n_params(net), steps=r["steps"],
               sep_ok=sep["ok"], sep_H=sep["H"], sep_ledger=sep["ledger"], sep_seconds=sep["seconds"], sep_params=sep["params"], sepf_ok=sepf["ok"], sepf_H=sepf["H"], sepf_ledger=sepf["ledger"], sepf_seconds=sepf["seconds"], sepf_params=sepf["params"],
               open_frac=[c[1] / net.H for c in costs], ans_shared=[c[0] for c in costs], ans_sep=sc, time=timings(net, tasks, nets, views))
    return row


def e2(seed, hp):
    tasks, D, nout = bracket_tasks()
    L = Learner(tasks, D, len(tasks), nout, seed, hp); r = L.run(); net = L.net
    sep, nets, views = sep_run(tasks, D, nout, seed, hp); sepf, _, _ = sep_run(tasks, D, nout, seed, hp, full=True)
    costs = [answer_cost(net, t) for t in tasks]; sc = [(v["x"].shape[1] + 1) * n_.H + (n_.H + 1) * v["y"].shape[1] for n_, v in zip(nets, views)]
    row = dict(all_ok=r["all_ok"], H=net.H, ledger=r["ledger"], seconds=r["seconds"], params=n_params(net), steps=r["steps"], order=[l["task"] for l in L.log],
               log=L.log, sep_ok=sep["ok"], sep_H=sep["H"], sep_ledger=sep["ledger"], sep_seconds=sep["seconds"], sep_params=sep["params"], sepf_ok=sepf["ok"], sepf_H=sepf["H"], sepf_ledger=sepf["ledger"], sepf_seconds=sepf["seconds"], sepf_params=sepf["params"],
               open_frac=[c[1] / net.H for c in costs], ans_shared=[c[0] for c in costs], ans_sep=sc, time=timings(net, tasks, nets, views))
    if seed == SEEDS[0] and not os.environ.get("NH_TAG"):                                                   # save, reload with ordinary tools, answer with nothing else attached
        path = os.path.join(SCR, f"nohands_brackets_{seed}.pt"); save_artifact(net, path)
        net2 = load_artifact(path); same = True; right = {}
        with torch.no_grad():
            for t in tasks:
                ii = onehot(t["slot"], net2.K, len(t["x"])); o1 = net(t["x"], ii); o2 = net2(t["x"], ii)
                same &= bool(torch.equal(o1, o2)); right[t["name"]] = ((o2 > 0) == (t["y"] > 0)).all(1).float().mean().item()
        row["reload"] = dict(path=path, identical_outputs=same, accuracy_after_reload=right, bytes=os.path.getsize(path))
    return row


def sums_task(seed, held=1 / 3, V=8, enc="num"):
    """a+b for digits 0..7 (64 questions, a random third held back). enc 'num': a and b are two scalar inputs (value/7) and the answer is
    a thermometer (is the sum at least k, k=1..14): a rule 'add' is within reach of one neuron. enc 'onehot': one-hot digits, one-hot sum."""
    pairs = [(a, b) for a in range(V) for b in range(V)]; rng = np.random.default_rng(seed); perm = rng.permutation(len(pairs))
    nh = int(round(len(pairs) * held)); idx_h, idx_t = perm[:nh], perm[nh:]
    def make(ix):
        if enc == "num":
            x = torch.tensor([[pairs[i][0] / 7, pairs[i][1] / 7] for i in ix], dtype=torch.float32)
            y = torch.tensor([[1.0 if sum(pairs[i]) >= k else -1.0 for k in range(1, 15)] for i in ix])
            return x, y
        x = torch.zeros(len(ix), 2 * V); y = -torch.ones(len(ix), 2 * V - 1)
        for r, i in enumerate(ix):
            a, b = pairs[i]; x[r, a] = 1; x[r, V + b] = 1; y[r, a + b] = 1
        return x, y
    xt, yt = make(idx_t); xh, yh = make(idx_h)
    return dict(name="sums", slot=0, x=xt, y=yt, cols=list(range(xt.shape[1]))), (xh, yh)


def e3(seed, hp):
    out = {}
    for enc in ("num", "onehot"):
        t, (xh, yh) = sums_task(seed, enc=enc); D, no = t["x"].shape[1], t["y"].shape[1]
        for arm, h in (("grown", dict(n0=1, grow=1, wd=0.0)), ("big", dict(n0=64, grow=0, wd=0.0))):
            L = Learner([t], D, 0, no, seed, dict(hp, prune=False, remove_idle=False, max_steps=4000, **h), use_gate=False); r = L.run(); net = L.net
            with torch.no_grad(): o = net(xh); ah = ((o > 0) == (yh > 0)).all(1).float().mean().item()
            out[f"{arm}_{enc}"] = dict(train_right=r["final"]["sums"], heldback_right=ah, H=net.H, ledger=r["ledger"], seconds=r["seconds"])
    return out


EXPS = dict(e1=lambda s, hp: e1(s, hp), e2=e2, e3=e3, e4=lambda s, hp: e1(s, hp, lam=0.02))
if __name__ == "__main__":
    exp = sys.argv[1]; SEEDS = [int(s) for s in sys.argv[2].split(",")]; hp = dict(BASE, **(json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}))
    out = f"{HERE}/rows_{exp}{os.environ.get('NH_TAG', '')}.json"; rows = json.load(open(out)) if os.path.exists(out) else {}
    for sd in SEEDS:
        if str(sd) in rows: continue
        t0 = time.time(); rows[str(sd)] = EXPS[exp](sd, hp); json.dump(rows, open(out, "w"))
        print(exp, sd, f"{time.time() - t0:.0f}s", {k: v for k, v in rows[str(sd)].items() if k in ("all_ok", "H", "sep_H", "ledger", "sep_ledger")}, flush=True)
