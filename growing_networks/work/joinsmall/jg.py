"""joinsmall (round eleven): shared groups where a task that joins a group reads only PART of the group's neurons.

A group is one hidden layer of tanh neurons (matrix W, biases b). Every task has its OWN answer nodes (head Wo, bo) that read only the
task's PART S of the group (a list of neuron numbers). A task never reads, and never changes through its own loss, neurons outside S.
Ledger as in growshared/gg.py: a training step on q questions costs 3*C*q, a test C*q, with C = |S|*(dc+1) + nk*(|S|+1)
(dc = input columns that are not constant on the tasks of the group, nk = the task's answer nodes). Probe, warm-up, growth, practice,
tests are all charged. One-task groups with part = everything are separate networks grown from small with a warm-up (arm sep_j).

Join test (rule JT): for each group, `copy`: the loss of the most recent task of the group that has the same answer nodes (a donor), run
on 32 of the new task's questions; `probe`: train a new head for `probe_steps` steps on the group's frozen neuron outputs (32 questions)
and take its loss on 32 other questions (the same ones if the task has fewer than 64). Join the group with the lowest test loss if it is
below thr*ln 2, else start a group of n0 neurons.
Part rule (PR): all | probe (largest |probe head weight|) | corr (largest |correlation| of neuron output with the task's answers on the
32 questions) | donor (largest |donor head weight|). Starts with min(N, part_n0) neurons. Widening: on a stall, first add `widen` more
neurons of the group in the same order, and only when none is left add `grow` new neurons.
Practice: old tasks of the group are tested every test_every steps; the n_old worst slipped ones are practised every `lesson_every` steps.
Weights that existed before the task started move at lr*lr_shared (0 = locked).
"""
import sys, math
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growshared")
import torch
torch.set_num_threads(1)
LN2 = math.log(2)

HPJ = dict(n0=16, lr=0.1, lr_shared=0.5, grow=24, warm=10, qwarm=32, test_every=10, check=20, stall=0.9, n_old=1, lesson_every=4,
           thr=0.5, qcheck=32, join_test="copy", part_rule="all", part_n0=16, widen=8, part_sizes=(8, 16, 24, 32), part_tol=0.1, probe_steps=10, probe_lr=0.1,
           init_in=0.5, max_steps=4000, skip_learned=True, grow_join=None, warm_join=None, head_steps=0, head_lr=0.3)


def bce(o, y): return torch.nn.functional.binary_cross_entropy_with_logits(o, (y > 0).float())


class Grp:
    def __init__(s, D, n0, seed, init_in):
        s.g = torch.Generator().manual_seed(seed); s.D = D; s.init_in = init_in
        s.W = (torch.randn(n0, D, generator=s.g) * init_in).requires_grad_(True); s.b = torch.zeros(n0, requires_grad=True)
        s.colmask = torch.zeros(D); s.tasks = []

    @property
    def N(s): return s.W.shape[0]

    def add(s, k):
        with torch.no_grad():
            s.W = torch.cat([s.W, torch.randn(k, s.D, generator=s.g) * s.init_in]).requires_grad_(True)
            s.b = torch.cat([s.b, torch.zeros(k)]).requires_grad_(True)

    def dc(s): return int(s.colmask.sum())


class T:
    """one task inside a group: data, its answer nodes, its part."""
    def __init__(s, t, S, nk, gen, sc):
        s.name = t["name"]; s.x = t["x"]; s.y = t["y"][:, t["ycols"]]; s.nk = nk; s.S = list(S)
        s.keys = [(("B" if t["name"] in ("B1", "B2", "B3", "B4") else t["name"]), int(c)) for c in t["ycols"].tolist()]
        s.Wo = (torch.randn(nk, len(S), generator=gen) * sc).requires_grad_(True); s.bo = torch.zeros(nk, requires_grad=True)


def Cost(g, m): return len(m.S) * (g.dc() + 1) + m.nk * (len(m.S) + 1)


def out(g, m, x):
    S = torch.tensor(m.S)
    return torch.tanh(x @ g.W[S].T + g.b[S]) @ m.Wo.T + m.bo


def right(g, m):
    with torch.no_grad(): return ((out(g, m, m.x) > 0) == (m.y > 0)).all(1).float().mean().item()


class Adam:
    def __init__(s, g, lr, f, n_old_rows):
        s.g = g; s.lr = lr; s.f = f; s.t = 0; s.st = {}; s.nold = n_old_rows

    def step(s, items):
        """items: list of (tensor, lr_factor_for_old, kind) where kind 'rows' = W/b rows (rows < nold are shared), 'head' = factor given."""
        s.t += 1; b1, b2, eps = 0.9, 0.999, 1e-8
        with torch.no_grad():
            for p, fac, rows in items:
                if p.grad is None: continue
                m, v = s.st.get(id(p), (torch.zeros_like(p), torch.zeros_like(p)))
                m = b1 * m + (1 - b1) * p.grad; v = b2 * v + (1 - b2) * p.grad ** 2; s.st[id(p)] = (m, v)
                u = (m / (1 - b1 ** s.t)) / ((v / (1 - b2 ** s.t)).sqrt() + eps)
                if rows:        # per-row factor: rows that existed before the task move at lr*f
                    lr = torch.full((p.shape[0],) + (1,) * (p.dim() - 1), s.lr); lr[:s.nold] = s.lr * s.f
                else: lr = s.lr * fac
                p -= lr * u; p.grad = None


def probe(g, x, y, nk, hp, bill):
    """Train a new head on the frozen outputs of ALL neurons of g (fit questions: first qcheck; judge: the next qcheck if the task has them)."""
    q = hp["qcheck"]; xf, yf = x[:q], y[:q]
    if len(x) >= 2 * q: xe, ye = x[q:2 * q], y[q:2 * q]
    else: xe, ye = xf, yf
    N = g.N; c_h = N * (g.dc() + 1)
    with torch.no_grad():
        Hf = torch.tanh(xf @ g.W.T + g.b); He = Hf if xe is xf else torch.tanh(xe @ g.W.T + g.b)
    bill["check"] += c_h * len(xf) + (0 if xe is xf else c_h * len(xe))
    Wp = torch.zeros(nk, N, requires_grad=True); bp = torch.zeros(nk, requires_grad=True); o = torch.optim.Adam([Wp, bp], lr=hp["probe_lr"])
    for _ in range(hp["probe_steps"]):
        o.zero_grad(); bce(Hf @ Wp.T + bp, yf).backward(); o.step(); bill["check"] += 3 * nk * (N + 1) * len(xf)
    with torch.no_grad(): L = bce(He @ Wp.T + bp, ye).item(); bill["check"] += nk * (N + 1) * len(xe)
    return L, Wp.detach(), bp.detach(), Hf


def donor_of(g, t):
    keys = [(("B" if t["name"] in ("B1", "B2", "B3", "B4") else t["name"]), int(c)) for c in t["ycols"].tolist()]
    for m in reversed(g.tasks):
        if all(k in m.keys for k in keys): return m, keys
    return None, keys


def check_group(g, t, hp, bill):
    """returns (loss, info) where info carries what the part rule and the head start need."""
    x = t["x"]; q = hp["qcheck"]; y = t["y"][:, t["ycols"]]; nk = len(t["ycols"]); res = []
    don, keys = donor_of(g, t)
    if hp["join_test"] in ("copy", "both") and don is not None:
        with torch.no_grad():
            o = out(g, don, x[:q]) ; pos = [don.keys.index(k) for k in keys]
            L = bce(o[:, pos], y[:q]).item()
        bill["check"] += Cost(g, don) * q; res.append((L, dict(kind="copy", donor=don, pos=pos)))
    if hp["join_test"] in ("probe", "both") or (hp["join_test"] == "copy" and don is None):
        L, Wp, bp, H = probe(g, x, y, nk, hp, bill); res.append((L, dict(kind="probe", Wp=Wp, bp=bp, H=H)))
    return min(res, key=lambda r: r[0])


def choose_part(g, t, info, hp, bill):
    N = g.N; rule = hp["part_rule"]
    if rule == "all" or N <= hp["part_n0"]: return list(range(N)), []
    nk = len(t["ycols"]); y = t["y"][:, t["ycols"]]; q = hp["qcheck"]
    if rule == "fit":
        # smallest part (sizes in part_sizes) whose restricted head still gives loss <= part_tol on the check questions
        with torch.no_grad():
            H = torch.tanh(t["x"][:q] @ g.W.T + g.b); bill["check"] += N * (g.dc() + 1) * q
            if info["kind"] == "copy":
                d = info["donor"]; Wf = torch.zeros(nk, N); Wf[:, d.S] = d.Wo[info["pos"]]; bf = d.bo[info["pos"]]
            else: Wf, bf = info["Wp"], info["bp"]
            order = torch.argsort(Wf.abs().sum(0), descending=True).tolist()
            for m in list(hp["part_sizes"]) + [N]:
                m = min(m, N); idx = torch.tensor(order[:m]); L = bce(H[:, idx] @ Wf[:, idx].T + bf, y[:q]).item(); bill["check"] += nk * (m + 1) * q
                if L <= hp["part_tol"] or m == N: return order[:m], order[m:]
    if rule == "donor" and info["kind"] == "copy":
        sc = torch.zeros(N); d = info["donor"]
        with torch.no_grad(): sc[torch.tensor(d.S)] = d.Wo.abs().sum(0)
    elif rule == "probe" and info["kind"] == "probe": sc = info["Wp"].abs().sum(0)
    elif rule == "corr":
        with torch.no_grad():
            H = torch.tanh(t["x"][:q] @ g.W.T + g.b); bill["check"] += N * (g.dc() + 1) * q + 4 * N * q * nk
            Hc = H - H.mean(0); yc = (y[:q] > 0).float(); yc = yc - yc.mean(0)
            cor = (Hc.T @ yc) / ((Hc.norm(dim=0)[:, None] + 1e-6) * (yc.norm(dim=0)[None] + 1e-6)); sc = cor.abs().max(1).values
    else:    # rule needs something the check did not produce: fall back to a quick probe
        L, Wp, bp, H = probe(g, t["x"], y, nk, hp, bill); sc = Wp.abs().sum(0)
    order = torch.argsort(sc, descending=True).tolist()
    m0 = hp["part_n0"]
    return order[:m0], order[m0:]


def head_start(g, m, info, t):
    """the new head's start: donor's head (restricted to the part), or the probe head restricted to the part, or zeros."""
    if info is None: return
    with torch.no_grad():
        if info["kind"] == "copy":
            d = info["donor"]; pd = {n: i for i, n in enumerate(d.S)}
            for j, n in enumerate(m.S):
                if n in pd: m.Wo[:, j] = d.Wo[info["pos"]][:, pd[n]]
            m.bo[:] = d.bo[info["pos"]]
        else:
            m.Wo[:] = info["Wp"][:, m.S]; m.bo[:] = info["bp"]


def learn(g, m, hp, bill, first, rest):
    old = g.tasks[:-1] if g.tasks and g.tasks[-1] is m else g.tasks
    Nb = g.N; q = len(m.x); acc = {o.name: 0.0 for o in old}
    opt = Adam(g, hp["lr"], hp["lr_shared"], Nb if old else 0)

    def t_old(names=None):
        c = 0
        for o in old:
            acc[o.name] = right(g, o); c += Cost(g, o) * len(o.x)
        return c
    if old and hp["skip_learned"]:
        a0 = right(g, m); bill["test_new"] += Cost(g, m) * q
        if a0 == 1.0:
            bill["test_old"] += t_old()
            if all(v == 1.0 for v in acc.values()): return True, 0, 0

    def items(les):
        it = [(g.W, None, True), (g.b, None, True), (m.Wo, 1.0, False), (m.bo, 1.0, False)]
        for o in les: it += [(o.Wo, hp["lr_shared"], False), (o.bo, hp["lr_shared"], False)]
        return it

    def loss(les, xs=None):
        xn, yn = (m.x, m.y) if xs is None else xs
        L = bce(out(g, m, xn), yn) * len(xn); n = len(xn)
        for o in les: L = L + bce(out(g, o, o.x), o.y) * len(o.x); n += len(o.x)
        return L / n
    nw = hp["warm"] if (hp["warm_join"] is None or not old) else hp["warm_join"]
    if nw:
        xw, yw = m.x[:hp["qwarm"]], m.y[:hp["qwarm"]]
        for _ in range(nw):
            loss([], (xw, yw)).backward(); opt.step(items([])); bill["warm"] += 3 * Cost(g, m) * len(xw)
    if old and hp["head_steps"]:                    # head-only steps on the frozen outputs of the part (cached once)
        S = torch.tensor(m.S)
        with torch.no_grad(): Hs = torch.tanh(m.x @ g.W[S].T + g.b[S])
        bill["warm"] += len(m.S) * (g.dc() + 1) * q
        ho = torch.optim.Adam([m.Wo, m.bo], lr=hp["lr"] * hp["head_lr"])
        for _ in range(hp["head_steps"]):
            ho.zero_grad(); bce(Hs @ m.Wo.T + m.bo, m.y).backward(); ho.step(); bill["warm"] += 3 * m.nk * (len(m.S) + 1) * q
    lessons = list(old[-hp["n_old"]:]) if (old and hp["lr_shared"] > 0) else []
    hist = []; ok = False; s = 0; grown = 0
    for s in range(1, hp["max_steps"] + 1):
        les = lessons if (s % hp["lesson_every"] == 0 or s <= 1) else []
        loss(les).backward(); opt.step(items(les))
        bill["train_new"] += 3 * Cost(g, m) * q; bill["train_old"] += sum(3 * Cost(g, o) * len(o.x) for o in les)
        if s % hp["test_every"] == 0:
            a_new = right(g, m); bill["test_new"] += Cost(g, m) * q
            if old:
                bill["test_old"] += t_old()
                if a_new == 1.0 and all(v == 1.0 for v in acc.values()): ok = True; break
                lessons = [o for o in sorted(old, key=lambda o: acc[o.name])[:hp["n_old"]] if acc[o.name] < 1.0] if hp["lr_shared"] > 0 else []
            elif a_new == 1.0: ok = True; break
            with torch.no_grad(): L = bce(out(g, m, m.x), m.y).item()
            hist.append(L); w = max(1, hp["check"] // hp["test_every"])
            if a_new < 1.0 and len(hist) > w and L > hp["stall"] * hist[-1 - w]:
                if rest:                                            # first widen the part with neurons the group already has
                    add = rest[:hp["widen"]]; del rest[:hp["widen"]]; m.S += add
                    with torch.no_grad(): m.Wo = torch.cat([m.Wo, torch.zeros(m.nk, len(add))], 1).requires_grad_(True)
                else:
                    k = hp["grow_join"] if (old and hp["grow_join"]) else hp["grow"]
                    n0 = g.N; g.add(k); add = list(range(n0, n0 + k)); m.S += add; grown += k
                    with torch.no_grad(): m.Wo = torch.cat([m.Wo, torch.zeros(m.nk, k)], 1).requires_grad_(True)
                opt = Adam(g, hp["lr"], hp["lr_shared"], Nb if old else 0); hist = []
    return ok, s, grown


def teach(tasks, seed, hp=None, keep=False):
    hp = dict(HPJ, **(hp or {})); D = tasks[0]["x"].shape[1]
    groups = []; stages = []; all_ok = True
    bill = dict(train_new=0, train_old=0, test_new=0, test_old=0, warm=0, check=0)
    for i, t in enumerate(tasks):
        w0 = sum(bill.values()); b0 = dict(bill); rec = dict(task=t["name"]); best = None; nk = len(t["ycols"])
        for gi, g in enumerate(groups):
            if hp["thr"] <= 0: break
            L, info = check_group(g, t, hp, bill); rec.setdefault("check", {})[gi] = round(L, 3)
            if best is None or L < best[0]: best = (L, gi, info)
        if best is not None and best[0] < hp["thr"] * LN2:
            gi = best[1]; g = groups[gi]; info = best[2]; S, rest = choose_part(g, t, info, hp, bill)
        else:
            gi = len(groups); g = Grp(D, hp["n0"], seed * 1000 + i, hp["init_in"]); groups.append(g); S, rest = list(range(g.N)), []; info = None
        first = not g.tasks
        m = T(t, S, nk, g.g, 0.3 if first else 0.0)
        if not first: head_start(g, m, info, t)
        g.colmask = torch.maximum(g.colmask, (t["x"].std(0) > 0).float()); g.tasks.append(m)
        ok, s, grown = learn(g, m, hp, bill, first, rest)
        rec.update(group=gi, new_group=first, steps=s, ok=ok, part=len(m.S), n=g.N, grown=grown, compute=sum(bill.values()) - w0, bill={k: bill[k] - b0[k] for k in bill}); stages.append(rec)
        if not ok: all_ok = False; break
    final = {m.name: right(g, m) for g in groups for m in g.tasks}
    memory = sum(g.N * (g.dc() + 1) + sum(m.nk * (len(m.S) + 1) for m in g.tasks) for g in groups)
    perq = {m.name: Cost(g, m) for g in groups for m in g.tasks}                       # answering cost counting only the part (needs a gate)
    perq_all = {m.name: g.N * (g.dc() + 1) + m.nk * (g.N + 1) for g in groups for m in g.tasks}   # answering cost running every neuron of the group
    return dict(stages=stages, all_ok=all_ok and len(final) == len(tasks) and all(v == 1.0 for v in final.values()), compute=sum(bill.values()), bill=bill,
                N=sum(g.N for g in groups), groups=[[m.name for m in g.tasks] for g in groups], memory=memory, perq=perq, perq_all=perq_all,
                steps=sum(s["steps"] for s in stages), kept=groups if keep else None)
