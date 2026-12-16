"""dp.py (20261216, agent `deepshallow`, round thirteen): many cheap runs of one target task taught under a RULE OF TEACHING,
then the kind of learning classified (memorised / lasting but memorised / rule learned but fragile / deep).

Words (as in wiki/Formal definitions.md, 2a): question = one input with its answer; task = all its questions; a third of each
task's questions is held back from training. Exposures to learn = steps until every training question is right (one step shows each
training question once). G = held-back accuracy; c = commonest-answer share among the held-back answers; d = commonest-answer share
among the TRAINING answers (the floor of durability); D = share of the target's training questions still right after two later tasks
were taught with no practice of the target.

KINDS (thresholds written down before any run, 20261216):
  not_learned        : some training question still wrong at the cap
  memorised          : learned, G - c <= 0.10, D - d < 0.25
  lasting_memorised  : learned, G - c <= 0.10, D - d >= 0.25
  partial            : learned, 0.10 < G - c < 0.25 (no clean call; reported apart)
  fragile_rule       : learned, G - c >= 0.25, D - d < 0.25
  deep               : learned, G - c >= 0.25, D - d >= 0.25
Everything here is true teaching (no shuffled answers). Nothing is written outside growing_networks/work/deepshallow/.
"""
from __future__ import annotations
import os, sys, copy, math, json, time
import numpy as np, torch

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../qualities"))
import ql

# target -> (set, related simpler tasks, two later tasks of other skill taught after, with no practice of the target)
TARGETS = {
    "add3": ("arith", ["n_add"], ["max3", "equal3"]),
    "add4": ("arith", ["n_add", "add3"], ["max3", "equal3"]),
    "sub3": ("arith", ["n_add"], ["max3", "equal3"]),
    "count6": ("count", ["count3", "count4"], ["parity4", "parity6"]),
    "lit_less": ("grid", ["strip1", "strip2"], ["par4_s", "par_s2"]),
    "lit_diff": ("grid", ["strip1", "strip2"], ["par4_s", "par_s2"]),
    "B2": ("bracket", ["B1"], ["c_all_ops", "n_mul"]),
    "max3": ("arith", ["n_add"], ["equal3", "sub3"]),
}
LATER_CAP = 3000

# ---------------------------------------------------------------- rules of teaching: every field is optional
BASE = dict(design="fixed", lr=0.003, wd=0.0, wait=150, cap=4000, noise_in=0.0, noise_w=0.0, drop=0.0, frac=1.0, prune=False,
            overlearn=0.0, prep="alone", opt="adam", anchor=0.0, later_lr=None, revisit=False, widen=0, lock=False, rng_loss=False)
RULES = {
    "r01_fixed": dict(),
    "r02_fixed_wd003": dict(wd=0.003),
    "r03_fixed_wd01": dict(wd=0.01),
    "r04_grown_wd003": dict(design="grown", lr=0.03, wd=0.003, wait=60, cap=6000),
    "r05_grown_wd01": dict(design="grown", lr=0.03, wd=0.01, wait=60, cap=6000),
    "r06_grown_wd003_prune": dict(design="grown", lr=0.03, wd=0.003, wait=60, cap=6000, prune=True),
    "r07_fixed_prune": dict(prune=True),
    "r08_fixed_noise_in": dict(noise_in=0.3),
    "r09_fixed_noise_w": dict(noise_w=0.1),
    "r10_fixed_dropout": dict(drop=0.3),
    "r11_fixed_half_questions": dict(frac=0.5),
    "r12_fixed_together": dict(prep="together"),
    "r13_fixed_related_first": dict(prep="related"),
    "r14_grown_together": dict(design="grown", lr=0.03, wd=0.003, wait=60, cap=6000, prep="together"),
    "r15_fixed_overlearn": dict(overlearn=0.02, cap=6000),
    "r16_fixed_wd01_overlearn": dict(wd=0.01, overlearn=0.02, cap=6000),
    "r17_grown_wd003_overlearn": dict(design="grown", lr=0.03, wd=0.003, wait=60, cap=8000, overlearn=0.05),
    "r18_grown_wd003_anchor": dict(design="grown", lr=0.03, wd=0.003, wait=60, cap=6000, anchor=1.0),
    "r19_fixed_wd01_anchor": dict(wd=0.01, anchor=1.0),
    "r20_fixed_lm": dict(opt="lm", cap=300),
    "r21_fixed_revisit": dict(revisit=True),
    "r22_grown_wd003_revisit": dict(design="grown", lr=0.03, wd=0.003, wait=60, cap=6000, revisit=True),
    "r23_grown_wd003_then_widen": dict(design="grown", lr=0.03, wd=0.003, wait=60, cap=6000, widen=16, overlearn=0.05),   # own idea
    "r24_grown_wd003_noise_in": dict(design="grown", lr=0.03, wd=0.003, wait=60, cap=6000, noise_in=0.3),                  # own idea
    "r25_grown_wd003_lowlater": dict(design="grown", lr=0.03, wd=0.003, wait=60, cap=6000, later_lr=0.003),                # own idea
    "r27_grown_wd003_lock": dict(design="grown", lr=0.03, wd=0.003, wait=60, cap=6000, lock=True),                         # own idea: later tasks may only add new neurons
    "r28_grown_wd003_anchor10": dict(design="grown", lr=0.03, wd=0.003, wait=60, cap=6000, anchor=10.0),
    "r29_grown_together_lock": dict(design="grown", lr=0.03, wd=0.003, wait=60, cap=6000, prep="together", lock=True),
    "r30_grown_wd003_overlearn_lock": dict(design="grown", lr=0.03, wd=0.003, wait=60, cap=8000, overlearn=0.05, lock=True),
    "r31_grown_wd003_range": dict(design="grown", lr=0.03, wd=0.003, wait=60, cap=6000, rng_loss=True),                  # own idea (outside hand: the teacher gives the answer range of the later task)
    "r32_grown_wd003_range_lock": dict(design="grown", lr=0.03, wd=0.003, wait=60, cap=6000, rng_loss=True, lock=True),
    "r33_fixed_range": dict(rng_loss=True),
    "r34_grown_wd01_range_lock": dict(design="grown", lr=0.03, wd=0.01, wait=60, cap=6000, rng_loss=True, lock=True),
    "r35_grown_together_range_lock": dict(design="grown", lr=0.03, wd=0.003, wait=60, cap=6000, prep="together", rng_loss=True, lock=True),
    "r36_grown_prune_range_lock": dict(design="grown", lr=0.03, wd=0.003, wait=60, cap=6000, prune=True, rng_loss=True, lock=True),
    "r26_fixed_wd01_together_overlearn": dict(wd=0.01, prep="together", overlearn=0.02, cap=6000),
}
for k in RULES: RULES[k] = {**BASE, **RULES[k]}
NO_PRACTICE = {k for k in RULES if not RULES[k]["revisit"]}


def ce_loss(net, X, y): return torch.nn.functional.cross_entropy(net(X), y)


def all_right(net, X, y):
    with torch.no_grad(): return bool((net(X).argmax(1) == y).all())


def make_net(world, o, seed):
    if o["design"] == "fixed": return ql.Net(world.D, world.V, 32 + (0), 32, 0, seed)
    return ql.Net(world.D, world.V, 24 + o["widen"], 1, 0, seed)


def prune_after(net, X, y):
    """Written rule: try removing live neurons, weakest outgoing weights first, keep each removal only if every training question is still right."""
    order = sorted([i for i in range(net.H) if net.alive[i] > 0], key=lambda i: float(net.W2[i].abs().sum()))
    for i in order:
        if net.nalive() <= 1: break
        net.alive[i] = 0
        if not all_right(net, X, y): net.alive[i] = 1


def lm_train(net, X, y, cap, margin=1.0):
    """Levenberg-Marquardt on a squared hinge (the method of finding Q5), fixed network. One iteration = one exposure of every question
    (rejected trial steps are counted as exposures too)."""
    names = ["W1", "b1", "W2", "b2"]
    ps = [getattr(net, n) for n in names]
    shapes = [p.shape for p in ps]; sizes = [p.numel() for p in ps]
    th = torch.cat([p.detach().flatten() for p in ps]).double()
    Xd = X.double(); alive = net.alive.double()
    Y = torch.nn.functional.one_hot(y, net.V).double() * 2 - 1   # +1 for the right answer, -1 for the others

    def unpack(t):
        out, i = [], 0
        for s, n in zip(shapes, sizes): out.append(t[i:i + n].view(s)); i += n
        return out

    def resid(t):
        W1, b1, W2, b2 = unpack(t)
        o = (torch.tanh(Xd @ W1 + b1) * alive) @ W2 + b2
        return torch.relu(margin - Y * o).flatten()
    mu, steps, expo = 1.0, 0, 0
    r = resid(th)
    for it in range(cap):
        steps += 1; expo += 1
        with torch.no_grad():
            for p, v in zip(ps, unpack(th)): p.copy_(v.float())
        if all_right(net, X, y): return dict(steps=steps - 1 if False else steps, learned=True, exposures=expo)
        J = torch.autograd.functional.jacobian(resid, th)
        g = J.T @ r; A = J.T @ J
        for _ in range(12):
            expo += 1
            try:
                d = torch.linalg.solve(A + mu * torch.eye(len(th), dtype=A.dtype), -g)
            except Exception:
                mu *= 10; continue
            r2 = resid(th + d)
            if float(r2 @ r2) < float(r @ r):
                th, r, mu = th + d, r2, max(mu / 3, 1e-7); break
            mu *= 4
    with torch.no_grad():
        for p, v in zip(ps, unpack(th)): p.copy_(v.float())
    return dict(steps=steps, learned=all_right(net, X, y), exposures=expo)


def train(net, world, tasks, o, cap=None, lr=None, aux_tasks=None, revisit_tasks=None, anchor_to=None, rng=None, qseed=0, lock_old=False, mask_range=False):
    """Teach `tasks` together until every (used) training question is right. Returns steps (= exposures of each shown question),
    learned, compute (3 x questions x live connections per step), number of different questions shown."""
    cap = cap or o["cap"]; lr = lr or o["lr"]
    idx = {t: world.data[t]["tr"] for t in tasks}
    if o["frac"] < 1.0:      # fewer different questions shown
        g = np.random.default_rng(qseed)
        idx = {t: torch.tensor(np.sort(g.permutation(idx[t].numpy())[:max(8, int(round(o["frac"] * len(idx[t]))))])) for t in tasks}
    X = torch.cat([world.data[t]["X"][idx[t]] for t in tasks]); y = torch.cat([world.data[t]["y"][idx[t]] for t in tasks])
    # the 'all right' check is always on ALL training questions of the tasks (not only the ones shown)
    Xa = torch.cat([world.data[t]["X"][world.data[t]["tr"]] for t in tasks]); ya = torch.cat([world.data[t]["y"][world.data[t]["tr"]] for t in tasks])
    if o["opt"] == "lm" and anchor_to is None:
        r = lm_train(net, X, y, cap)
        nq = len(y); r2 = dict(steps=r["exposures"], learned=all_right(net, Xa, ya), compute=3 * nq * 32 * (world.D + world.V + 1) * r["exposures"], nshown=nq)
        return r2
    if o["opt"] == "lm":      # later tasks in an LM-taught network: ordinary Adam
        o = {**o, "opt": "adam"}
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    grow = o["design"] == "grown"
    wd = o["wd"]
    hist, last_add, comp, steps = [], 0, 0, 0
    over_left = None
    gen = torch.Generator().manual_seed(qseed + 99)
    next_rev, gap = 10, 10
    old = (net.alive > 0).clone() if lock_old else None
    amask = None
    if mask_range:
        amask = torch.zeros(net.V, dtype=torch.bool); amask[torch.unique(y)] = True
    p0 = None if anchor_to is None else [p.detach().clone() for p in net.parameters()]
    Xr = yr = None
    if revisit_tasks:
        Xr = torch.cat([world.data[t]["X"][world.data[t]["tr"]] for t in revisit_tasks]); yr = torch.cat([world.data[t]["y"][world.data[t]["tr"]] for t in revisit_tasks])
    learned = False
    for s in range(1, cap + 1):
        steps = s
        opt.zero_grad()
        Xin = X
        if o["noise_in"] > 0: Xin = X + o["noise_in"] * torch.randn(X.shape, generator=gen)
        if o["noise_w"] > 0:
            nz = o["noise_w"] * torch.randn(net.W1.shape, generator=gen)
            with torch.no_grad(): net.W1.add_(nz)
        h = torch.tanh(Xin @ net.W1 + net.b1) * net.alive
        if o["drop"] > 0 and over_left is None:
            h = h * (torch.rand(h.shape, generator=gen) > o["drop"]).float() / (1 - o["drop"])
        out = h @ net.W2 + net.b2
        if amask is not None: out = out.masked_fill(~amask, -1e4)
        loss = torch.nn.functional.cross_entropy(out, y)
        if Xr is not None and s >= next_rev:     # spaced revisit: the target is shown again at growing intervals (10, 20, 40, ...)
            loss = loss + torch.nn.functional.cross_entropy(net(Xr), yr)
            gap *= 2; next_rev = s + gap
        if wd > 0: loss = loss + 0.5 * wd * ((net.W1 ** 2) * net.alive).sum()
        if anchor_to is not None and o["anchor"] > 0:
            loss = loss + 0.5 * o["anchor"] * sum(((p - q) ** 2).sum() for p, q in zip(net.parameters(), p0))
        comp += 3 * len(y) * net.nalive() * (net.D + net.V + 1)
        loss.backward()
        if old is not None:
            net.W1.grad[:, old] = 0; net.b1.grad[old] = 0; net.W2.grad[old] = 0; net.b2.grad.zero_()
        if o["noise_w"] > 0:
            with torch.no_grad(): net.W1.sub_(nz)
        with torch.no_grad():
            noisy = o["noise_in"] > 0 or o["noise_w"] > 0 or o["drop"] > 0
            if noisy or o["frac"] < 1.0:
                right = all_right(net, Xa, ya) if amask is None else bool((net(Xa).masked_fill(~amask, -1e4).argmax(1) == ya).all()); comp += 3 * len(ya) * net.nalive() * (net.D + net.V + 1)
            else:
                right = bool((out.argmax(1) == y).all())
            if right and not learned:
                learned = True
                over_left = o["overlearn"] if anchor_to is None else 0.0
            if learned:
                if not over_left or over_left <= 0 or float(ce_loss(net, Xa, ya)) <= over_left or s >= cap: break
        opt.step()
        if grow:
            hist.append(float(loss))
            if s - last_add >= o["wait"] and net.nalive() < net.H and len(hist) > o["wait"] and hist[-1] > 0.99 * hist[-1 - o["wait"]]:
                k = net.nalive()
                with torch.no_grad(): net.alive[k] = 1; net.W2[k] = torch.randn(net.V, generator=gen) * 0.1
                last_add = s
    if amask is not None:
        with torch.no_grad(): lrn = bool((net(Xa).masked_fill(~amask, -1e4).argmax(1) == ya).all())
    else: lrn = all_right(net, Xa, ya)
    return dict(steps=steps, learned=lrn, compute=comp, nshown=len(y))


def acc_idx(net, world, t, which):
    d = world.data[t]; return ql.acc(net, d["X"], d["y"], d[which])


def run(rule, target, seed):
    """One run: one rule of teaching, one target task, one random start. Returns a flat dict."""
    o = RULES[rule]
    setname, A, L = TARGETS[target]
    world = ql.World(setname, "ordered", seed)
    net = make_net(world, o, seed)
    t0 = time.time()
    res = dict(rule=rule, target=target, seed=seed, set=setname)
    comp = 0; E_prep = 0
    if o["prep"] == "related":
        for a in A:
            r = train(net, world, [a], o, cap=3000, qseed=seed); E_prep += r["steps"]; comp += r["compute"]
    tasks = [target] + (A if o["prep"] == "together" else [])
    probe_steps = {}
    r = train(net, world, tasks, o, qseed=seed)
    if o["prune"] and r["learned"]:
        Xa = torch.cat([world.data[t]["X"][world.data[t]["tr"]] for t in tasks]); ya = torch.cat([world.data[t]["y"][world.data[t]["tr"]] for t in tasks])
        prune_after(net, Xa, ya)
    if o["widen"] and r["learned"]:     # OWN IDEA: after the rule is found by growth, switch on spare neurons and keep learning under weight decay
        k0 = net.nalive()
        with torch.no_grad():
            for k in range(k0, min(net.H, k0 + o["widen"])):
                net.alive[k] = 1; net.W2[k] = torch.randn(net.V) * 0.05
        r_w = train(net, world, tasks, {**o, "design": "fixed", "overlearn": 0.05}, cap=3000, qseed=seed)
        comp += r_w["compute"]; res["E_widen"] = r_w["steps"]
    comp += r["compute"]
    res.update(E=r["steps"], E_prep=E_prep, learned=bool(r["learned"]), compute=comp, nshown=r["nshown"], n_live=net.nalive())
    d = world.data[target]
    res["train_acc"] = acc_idx(net, world, target, "tr"); res["G"] = acc_idx(net, world, target, "he")
    res["c"] = world.data[target]["common_he"]
    ytr = d["y"][d["tr"]]; res["d"] = float((ytr == torch.bincount(ytr, minlength=world.V).argmax()).float().mean())
    res["n_heldback"] = int(len(d["he"]))
    res["wnorm"] = float(((net.W1 ** 2) * net.alive).sum() ** 0.5)
    res["wnorm_per_neuron"] = res["wnorm"] / max(net.nalive(), 1)
    with torch.no_grad():
        out = net(d["X"][d["tr"]]); srt = out.sort(1, descending=True).values
        res["margin"] = float((srt[:, 0] - srt[:, 1]).mean()); res["ce_train"] = float(ce_loss(net, d["X"][d["tr"]], d["y"][d["tr"]]))
        H = net.hidden(d["X"]).numpy()[:, net.alive.numpy() > 0]
    Hc = H - H.mean(0); ev = np.clip(np.linalg.eigvalsh(Hc.T @ Hc / len(Hc)), 0, None)
    res["pr"] = float(ev.sum() ** 2 / max((ev ** 2).sum(), 1e-12))
    # later tasks, no practice of the target (unless the rule is a revisit rule, then it is practice and is labelled so)
    n3 = copy.deepcopy(net)
    res['later_E'] = []; res['later_learned'] = []; res['later_live_added'] = 0; live0 = n3.nalive()
    for b in L:
        lr_b = o["later_lr"] or o["lr"]
        rb = train(n3, world, [b], {**o, "frac": 1.0, "overlearn": 0.0, "noise_in": 0.0, "noise_w": 0.0, "drop": 0.0},
                   cap=LATER_CAP if o["design"] == "fixed" else 5000, lr=lr_b, anchor_to=(True if o["anchor"] > 0 else None),
                   revisit_tasks=([target] if o["revisit"] else None), qseed=seed, lock_old=o["lock"], mask_range=o["rng_loss"])
        comp += rb["compute"]; res['later_E'].append(rb['steps']); res['later_learned'].append(bool(rb['learned']))
    res['later_live_added'] = n3.nalive() - live0
    res["D"] = acc_idx(n3, world, target, "tr"); res["G_after"] = acc_idx(n3, world, target, "he")
    res["practice"] = bool(o["revisit"])
    res["kind"] = classify(res)
    res["secs"] = time.time() - t0
    return res


def classify(r):
    if not r["learned"]: return "not_learned"
    gg = r["G"] - r["c"]; dd = r["D"] - r["d"]
    dur = dd >= 0.25
    if gg <= 0.10: return "lasting_memorised" if dur else "memorised"
    if gg < 0.25: return "partial"
    return "deep" if dur else "fragile_rule"


if __name__ == "__main__":
    rule, target, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    print(json.dumps(run(rule, target, seed), indent=1, default=float))
