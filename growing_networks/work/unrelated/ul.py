"""unrelated (round seven): milestone ratio for families of tasks with different amounts in common.
Learner = the `brackets` network (bnet.Net), ledger = milestone's: one question costs C multiply-adds, a training step
on q questions 3*C*q, a test on q questions C*q. Tasks live in one input layout; each task has `x` (all columns, the
layout the shared network sees), `cols` (the columns a separate network is given: its own, so separate networks are
never charged for columns that are constant for them), `y` (common answer nodes, +1/-1) and `ycols` (answer nodes it uses
alone)."""
import sys, os, json, itertools
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "brackets")); sys.path.insert(0, str(HERE.parent / "milestone"))
import numpy as np, torch
from bnet import Net, split
torch.set_num_threads(1)

# ---------------------------------------------------------------- tasks
V, S, Q = 8, 8, 500                       # number slots: 8 slots of 8 values, 500 fixed random questions


def pool(seed=7, q=Q, s=S, v=V):
    rng = np.random.default_rng(seed); return rng.integers(0, v, (q, s))


def onehot(a, v=V):
    out = np.zeros((a.shape[0], a.shape[1] * v), dtype=np.float32)
    for j in range(a.shape[1]): out[np.arange(len(a)), j * v + a[:, j]] = 1
    return out


OPS = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "rsub": lambda a, b: b - a,
       "less": lambda a, b: int(a < b), "greater": lambda a, b: int(a > b), "le": lambda a, b: int(a <= b),
       "ge": lambda a, b: int(a >= b), "equal": lambda a, b: int(a == b), "max": max, "min": min,
       "absdiff": lambda a, b: abs(a - b), "addmod": lambda a, b: (a + b) % V, "submod": lambda a, b: (a - b) % V,
       "mul": lambda a, b: a * b, "mulmod": lambda a, b: (a * b) % V, "neq": lambda a, b: int(a != b)}
OP16 = ["add", "sub", "max", "absdiff", "addmod", "submod", "mul", "min", "rsub", "mulmod", "equal", "less", "greater", "le", "ge", "neq"]


def finalize(raw):
    """raw: list of dict(name, x (Q,D) float, cols (list of column indices), ans (Q,) ints). Adds common answer nodes."""
    vals = sorted({int(v) for t in raw for v in t["ans"]})
    out = []
    for t in raw:
        y = -np.ones((len(t["ans"]), len(vals)), dtype=np.float32)
        for i, a in enumerate(t["ans"]): y[i, vals.index(int(a))] = 1
        used = np.where((y > 0).any(0))[0]
        out.append(dict(name=t["name"], x=torch.tensor(t["x"]), cols=torch.tensor(t["cols"]), y=torch.tensor(y),
                        ycols=torch.tensor(used), nout=len(vals), skill=t.get("skill", "")))
    return out


def with_selector(x, tid, T):
    sel = np.zeros((len(x), T), dtype=np.float32); sel[:, tid] = 1
    return np.concatenate([x, sel], 1)


def fam_pairs(kind, n, T=None):
    T = T or n
    """b_overlap / b_disjoint: the SAME operation (sum) on different pairs of slots."""
    a = pool(); x0 = onehot(a)
    if kind == "b_disjoint": pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    else: pairs = [(i, (i + 1) % S) for i in range(S)] + [(i, (i + 2) % S) for i in range(S)]
    raw = []
    for k in range(n):
        p, q = pairs[k]
        ans = a[:, p] + a[:, q]
        cols = list(range(p * V, p * V + V)) + list(range(q * V, q * V + V))
        raw.append(dict(name=f"sum_{p}_{q}", x=with_selector(x0, k, T), cols=cols, ans=ans))
    return finalize(raw)


def fam_ops(n, names=None, T=None):
    names = names or OP16[:n]; T = T or len(names)
    """c_ops: DIFFERENT operations on the SAME two numbers (slots 0 and 1)."""
    a = np.array([(p, q) for p in range(V) for q in range(V)]); x0 = onehot(a)
    raw = []
    for k, nm in enumerate(names[:n]):
        ans = np.array([OPS[nm](int(p), int(q)) for p, q in a[:, :2]])
        raw.append(dict(name=nm, x=with_selector(x0, k, T), cols=list(range(2 * V)), ans=ans))
    return finalize(raw)


def fam_random(kind, n, T=None):
    T = T or n
    """e_random: random 6x6 tables (answer 0..5) on slots 0,1 (e_same_pair) or on different pairs (e_pairs)."""
    a = pool() if kind == "e_pairs" else np.array([(p, q) for p in range(V) for q in range(V)]); x0 = onehot(a); raw = []
    pairs = [(i, (i + 1) % S) for i in range(S)] + [(i, (i + 2) % S) for i in range(S)]
    for k in range(n):
        g = np.random.default_rng(5000 + k); tab = g.integers(0, V, (V, V))
        p, q = (0, 1) if kind == "e_same_pair" else pairs[k]
        ans = tab[a[:, p], a[:, q]]
        raw.append(dict(name=f"rand{k}_{p}{q}", x=with_selector(x0, k, T), cols=list(range(p * V, p * V + V)) + list(range(q * V, q * V + V)), ans=ans))
    return finalize(raw)


def fam_nested(n, T=None):
    T = T or n
    """a_nested: chain tasks of increasing depth: task k is the sum mod 3 of the first k+3 slots (3-valued slots)."""
    Sn, Vn = 10, 3
    rng = np.random.default_rng(11); a = rng.integers(0, Vn, (800, Sn)); x0 = onehot(a, Vn); raw = []
    for k in range(n):
        d = k + 3; ans = a[:, :d].sum(1) % 3
        raw.append(dict(name=f"chain{d}", x=with_selector(x0, k, T), cols=list(range(d * Vn)), ans=ans))
    return finalize(raw)


# skills (d): number relations R*, logic L*, brackets B*, all in one concatenated layout (block per skill)
def skills_all():
    a = np.array([(p, q) for p in range(V) for q in range(V)]); xs_n = onehot(a)
    bits = np.array(list(itertools.product([0, 1], repeat=8)), dtype=np.int64)  # 256 logic questions
    xs_l = bits.astype(np.float32)                                           # 8 columns
    import data as bdata
    bt = {n: bdata.task_full(n) for n in ["B1", "B2", "B3"]}
    Db = bt["B1"]["x"].shape[1]
    D = 24 + Db
    def place(xblock, off, width):
        x = np.zeros((len(xblock), D), dtype=np.float32); x[:, off:off + width] = xblock; return x, list(range(off, off + width))
    raw = {}
    for nm, op in [("R_add", "add"), ("R_less_eq", None), ("R_max", "max"), ("R_absdiff", "absdiff")]:
        if nm == "R_less_eq": ans = np.array([int(p < q) + 2 * int(p == q) for p, q in a[:, :2]])   # a<b, a=b, a>b as 0/2/1 -> 3 classes
        else: ans = np.array([OPS[op](int(p), int(q)) for p, q in a[:, :2]])
        x, c = place(xs_n, 0, 16); raw[nm] = dict(name=nm, x=x, cols=c, ans=ans, skill="R")
    L = {"L_parity6": bits[:, :6].sum(1) % 2,
         "L_xor_and_or": ((bits[:, 0] ^ bits[:, 1]) & (bits[:, 2] ^ bits[:, 3])) | ((bits[:, 4] ^ bits[:, 5]) & bits[:, 6]),
         "L_dnf": (bits[:, 0] & bits[:, 1]) | (bits[:, 2] & bits[:, 3]) | (bits[:, 4] & bits[:, 5]) | (bits[:, 6] & bits[:, 7]),
         "L_majority": (bits.sum(1) >= 4).astype(int)}
    for nm, ans in L.items():
        x, c = place(xs_l, 16, 8); raw[nm] = dict(name=nm, x=x, cols=c, ans=ans, skill="L")
    for nm in ["B1", "B2", "B3"]:
        x, c = place(bt[nm]["x"].numpy(), 24, Db); raw[nm] = dict(name=nm, x=x, cols=c, ans=bt[nm]["ans"], skill="B")
    # logic answers 0/1 and bracket answers share node values with the numbers: answers are by value, as in B1..B4.
    # task-selector columns (one per task), so that two tasks on the same input block (R_add and R_max) can be told apart
    ids = ["R_add", "R_less_eq", "R_max", "R_absdiff", "L_parity6", "L_xor_and_or", "L_dnf", "L_majority", "B1", "B2", "B3"]
    for nm, t in raw.items():
        sel = np.zeros((len(t["x"]), len(ids)), dtype=np.float32); sel[:, ids.index(nm)] = 1
        t["x"] = np.concatenate([t["x"], sel], 1)
    fin = finalize(list(raw.values()))
    return {t["name"]: t for t in fin}


def bracket_family(names=("B1", "B2", "B3", "B4")):
    import data as bdata
    ts = bdata.common(list(names))
    out = []
    for n in names:
        t = ts[n]; out.append(dict(name=n, x=t["x"], cols=torch.arange(t["x"].shape[1]), y=t["y"],
                                   ycols=torch.where((t["y"] > 0).any(0))[0], nout=t["nout"], skill="B"))
    return out


D_LISTS = {2: ["R_add", "L_parity6"], 4: ["R_add", "L_xor_and_or", "B2", "R_max"],
           8: ["R_add", "L_parity6", "B1", "R_max", "L_xor_and_or", "B2", "R_absdiff", "L_dnf"]}
_SK = {}


def skills():
    if "s" not in _SK: _SK["s"] = skills_all()
    return _SK["s"]


def family(name, n):
    if name == "d_skills": return [skills()[k] for k in D_LISTS[n]]
    if name == "d_mixed": return [skills()[k] for k in D_LISTS[8]]
    if name == "d_grouped": return [skills()[k] for k in ["R_add", "R_max", "R_absdiff", "L_parity6", "L_xor_and_or", "L_dnf", "B1", "B2"]]
    if name == "a_brackets": return bracket_family()[:n]
    if name == "a_chain": return fam_nested(n)
    if name in ("b_disjoint", "b_overlap"): return fam_pairs(name, n)
    if name == "c_ops": return fam_ops(n)
    if name == "c_brief": return fam_ops(5, names=["add", "sub", "less", "equal", "max"])
    if name in ("e_same_pair", "e_pairs"): return fam_random(name, n)
    raise KeyError(name)


# ---------------------------------------------------------------- learners
def right(net, x, y):
    with torch.no_grad(): return ((net(x) > 0) == (y > 0)).all(1).float().mean().item()


def loss_of(net, x, y):
    with torch.no_grad(): return torch.nn.functional.binary_cross_entropy_with_logits(net(x), (y > 0).float()).item()


def make_net(D, nout, N, seed):
    n1, n2 = split(N); return Net(D, nout, n1, n2, None, seed=seed)


def alone(t, N, seed, lr=0.03, max_steps=4000, check=25):
    x = t["x"][:, t["cols"]]; y = t["y"][:, t["ycols"]]
    net = make_net(x.shape[1], y.shape[1], N, seed); C = net.connections(); Qn = len(x)
    opt = torch.optim.Adam(net.parameters(), lr=lr); tgt = (y > 0).float(); train = test = 0; ok = False; s = 0
    for s in range(1, max_steps + 1):
        opt.zero_grad(); torch.nn.functional.binary_cross_entropy_with_logits(net(x), tgt).backward(); opt.step()
        train += 3 * C * Qn
        if s % check == 0:
            test += C * Qn
            if right(net, x, y) == 1.0: ok = True; break
    return dict(task=t["name"], N=N, lr=lr, C=C, steps=s, ok=ok, compute=train + test)


def teach_sequence(tasks, N, seed, lr=0.03, max_steps=4000, test_every=10, n_old=2, lazy=True, skip_learned=True,
                   probe=0, keep_net=False):
    """One network, tasks in the given order. Each step trains the new task plus up to n_old old tasks (lazy: only old
    tasks found below fully-right at the last test, worst first). A stage ends when the new task and every old task are
    fully right at a test. skip_learned: a task already fully right when its stage starts costs one test only.
    probe=k: before each stage, also train a COPY of the network and a fresh network of the same size for k steps on the
    new task alone and record the loss (instrumentation, not counted in compute)."""
    D = tasks[0]["x"].shape[1]; nout = tasks[0]["nout"]
    net = make_net(D, nout, N, seed); C = net.connections(); stages = []; all_ok = True
    for i, t in enumerate(tasks):
        old = tasks[:i]; xn, yn = t["x"], t["y"]; qn = len(xn); rec = dict(task=t["name"])
        if probe:
            rec["loss0"] = loss_of(net, xn, yn)
            for key, base in (("loss_shared", net), ("loss_fresh", make_net(D, nout, N, seed + 777))):
                import copy
                nn_ = copy.deepcopy(base); o = torch.optim.Adam(nn_.parameters(), lr=lr); tg = (yn > 0).float()
                if key == "loss_fresh": rec["loss0_fresh"] = loss_of(nn_, xn, yn)
                for _ in range(probe):
                    o.zero_grad(); torch.nn.functional.binary_cross_entropy_with_logits(nn_(xn), tg).backward(); o.step()
                rec[key] = loss_of(nn_, xn, yn); rec["acc_" + key] = right(nn_, xn, yn)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        acc = {m["name"]: right(net, m["x"], m["y"]) for m in old}; test = qn * C + sum(len(m["x"]) * C for m in old)
        train_new = train_old = 0; tests = 1; ok = False; s = 0
        a0 = right(net, xn, yn)
        if skip_learned and a0 == 1.0 and all(v == 1.0 for v in acc.values()):
            ok = True
        else:
            lessons = list(old[-n_old:])   # as in milestone: the first ten steps always carry lessons on the last old tasks
            for s in range(1, max_steps + 1):
                x = torch.cat([xn] + [m["x"] for m in lessons]); y = torch.cat([yn] + [m["y"] for m in lessons])
                opt.zero_grad()
                torch.nn.functional.binary_cross_entropy_with_logits(net(x), (y > 0).float()).backward(); opt.step()
                train_new += 3 * C * qn; train_old += 3 * C * (len(x) - qn)
                if s % test_every == 0:
                    a_new = right(net, xn, yn); test += C * qn
                    for m in old: acc[m["name"]] = right(net, m["x"], m["y"]); test += C * len(m["x"])
                    tests += 1
                    if a_new == 1.0 and all(v == 1.0 for v in acc.values()): ok = True; break
                    lessons = [m for m in sorted(old, key=lambda m: acc[m["name"]])[:n_old] if (acc[m["name"]] < 1.0 or not lazy)]
        rec.update(steps=s, ok=ok, train_new=train_new, train_old=train_old, test=test, compute=train_new + train_old + test)
        stages.append(rec)
        if not ok: all_ok = False; break
    final = {t["name"]: right(net, t["x"], t["y"]) for t in tasks}
    r = dict(N=N, C=C, stages=stages, all_ok=all_ok and all(v == 1.0 for v in final.values()), final=final,
             compute=sum(s["compute"] for s in stages), steps=sum(s["steps"] for s in stages))
    if keep_net: r["net"] = net
    return r


def sep_bill(tasks, cfg, seed):
    """cfg: {taskname: (N, lr)}. Returns list of per-task results."""
    return [alone(t, cfg[t["name"]][0], seed, lr=cfg[t["name"]][1]) for t in tasks]
