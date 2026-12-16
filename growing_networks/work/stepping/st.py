"""stepping (round twelve): the two-arm test on the task bank.   20261216

One learner for every arm. A network = ONE hidden layer of tanh neurons, every weight always open (nothing is ever locked).
Input columns: the bank's 'ordered' code, left-aligned, padded with zeros to the widest task of the link (D columns).
Output slots: one slot per (kind, value): the numeric answer 'value v' is the same output neuron for every task that has that
answer; the yes/no answer is one neuron. A task reads only its own slots (a table kept by the program: this is a disclosed break of
the rule of no outside hands, question 2). If a task has input rows identical to those of an earlier task of the same link AND
shares a slot with it (the two would contradict each other with no instruction to tell them apart), it gets private slots.
Learning rules (the same for every task; nothing set by hand per task):
  * full-batch Adam, learning rate 0.1, one step = every training question of the task shown once (so q_train exposures);
  * loss = mean binary cross-entropy (with logits) over the task's slots and questions; a question is right when the sign of every
    slot of the task is right; the task is learned when every training question is right (tested every 5 steps);
  * stall rule: every step record the loss; when the loss is above 0.9 times its value 20 steps earlier and the task is not learned,
    add 8 neurons (random incoming weights N(0,0.5^2), outgoing weights 0), restart Adam, and wait 20 steps;
  * stop after max_steps steps (the task is then recorded as not learned).
Ledger: compute counts multiply-adds as in the project's ledger: a step on q questions costs 3*C*q, a test C*q (C = n*(D+1)+k*(n+1)).
"""
import sys, os, json, math, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "growing_networks", "work", "taskbank"))
import numpy as np
import torch
torch.set_num_threads(1)
import bank

LN2 = math.log(2)
HP = dict(n0=16, lr=0.1, grow=8, test_every=1, window=20, stall=0.9, init_in=0.5, max_steps=4000)

L_TASKS = ["rem4", "minus_one", "all_same3"]     # the three fixed later tasks for durability


# ------------------------------------------------------------------ task data
_CACHE = {}


def tdata(name):
    if name in _CACHE: return _CACHE[name]
    sp = bank.get(name)
    X = bank.BankRep(sp, "ordered").inputs().astype(np.float32)
    if sp.boolean:
        keys = [("b", 0)]; ans = np.array([1 if a else 0 for _, a in sp.questions])
        Y = np.where(ans[:, None] == 1, 1.0, -1.0).astype(np.float32)
    else:
        vals = sp.answer_values; keys = [("n", int(v)) for v in vals]
        ans = np.array([vals.index(a) for _, a in sp.questions])
        Y = np.array([[1.0 if a == v else -1.0 for v in vals] for _, a in sp.questions], dtype=np.float32)
    d = dict(name=name, X=X, Y=Y, keys=keys, ans=ans, q=len(X), width=X.shape[1])
    _CACHE[name] = d
    return d


def layout(order):
    """order: task names in the order of the link. Returns D, slot ids per task, number of slots, private flags."""
    D = max(tdata(n)["width"] for n in order)
    keymap, nslot, slots, private, rows = {}, 0, {}, {}, {}
    for n in order:
        t = tdata(n); pad = np.zeros((t["q"], D), np.float32); pad[:, :t["width"]] = t["X"]
        rows[n] = set(map(bytes, pad.astype(np.int8)))
        clash = False
        for m in order[:order.index(n)]:
            if rows[m] & rows[n] and set(slots[m]) & {keymap.get(k) for k in t["keys"]}: clash = True
        ids = []
        for k in t["keys"]:
            if clash: ids.append(nslot); nslot += 1
            else:
                if k not in keymap: keymap[k] = nslot; nslot += 1
                ids.append(keymap[k])
        slots[n] = ids; private[n] = clash
    return D, slots, nslot, private


def padded(name, D):
    t = tdata(name); X = np.zeros((t["q"], D), np.float32); X[:, :t["width"]] = t["X"]; return X


# ------------------------------------------------------------------ the network
class Net:
    def __init__(s, D, S, seed, hp=HP):
        s.hp = hp; g = torch.Generator().manual_seed(int(seed)); s.g = g; s.D = D; s.S = S
        s.W = (torch.randn(hp["n0"], D, generator=g) * hp["init_in"]).requires_grad_(True)
        s.b = torch.zeros(hp["n0"], requires_grad=True)
        s.V = (torch.randn(S, hp["n0"], generator=g) * 0.3).requires_grad_(True)
        s.c = torch.zeros(S, requires_grad=True)
        s.compute = 0.0; s.grown = 0

    @property
    def n(s): return s.W.shape[0]

    def params(s): return [s.W, s.b, s.V, s.c]

    def out(s, x, ids):
        h = torch.tanh(x @ s.W.T + s.b)
        return h @ s.V[ids].T + s.c[ids]

    def add(s, k):
        with torch.no_grad():
            s.W = torch.cat([s.W, torch.randn(k, s.D, generator=s.g) * s.hp["init_in"]]).requires_grad_(True)
            s.b = torch.cat([s.b, torch.zeros(k)]).requires_grad_(True)
            s.V = torch.cat([s.V, torch.zeros(s.V.shape[0], k)], 1).requires_grad_(True)
        s.grown += k

    def cost(s, k): return s.n * (s.D + 1) + k * (s.n + 1)


def bce(o, y): return torch.nn.functional.binary_cross_entropy_with_logits(o, (y > 0).float())


def right_share(net, X, Y, ids):
    with torch.no_grad(): o = net.out(X, ids)
    return ((o > 0) == (Y > 0)).all(1).float().mean().item()


def learn(net, X, Y, ids, max_steps=None):
    """teach one task on questions (X, Y). Returns dict(ok, steps, E (exposures), grown)."""
    hp = net.hp; max_steps = max_steps or hp["max_steps"]; q = len(X); k = len(ids)
    if right_share(net, X, Y, ids) == 1.0:
        net.compute += net.cost(k) * q
        return dict(ok=True, steps=0, E=0, grown=0)
    opt = torch.optim.Adam(net.params(), lr=hp["lr"]); hist = []; g0 = net.grown; ok = False; s = 0
    w = hp["window"] // hp["test_every"]
    for s in range(1, max_steps + 1):
        opt.zero_grad(); L = bce(net.out(X, ids), Y); L.backward(); opt.step()
        net.compute += 3 * net.cost(k) * q
        if s % hp["test_every"] == 0:
            with torch.no_grad(): o = net.out(X, ids); Lv = bce(o, Y).item(); r = ((o > 0) == (Y > 0)).all(1).all().item()
            net.compute += net.cost(k) * q
            if r: ok = True; break
            hist.append(Lv)
            if len(hist) > w and Lv > hp["stall"] * hist[-1 - w]:
                net.add(hp["grow"]); opt = torch.optim.Adam(net.params(), lr=hp["lr"]); hist = []
    return dict(ok=ok, steps=s, E=s * q, grown=net.grown - g0)


# ------------------------------------------------------------------ one life
def split(child, seed):
    rng = np.random.RandomState(seed * 31 + 7); q = tdata(child)["q"]; p = rng.permutation(q)
    nt = int(round(q * 2 / 3)); return np.sort(p[:nt]), np.sort(p[nt:])


def quick_test(net, child, D, ids, tr, seed):
    """finding O1/P1's test: 16 training questions of the child, no training: loss with the network's own slots (copy);
    and a fresh head trained 5 steps on the frozen neuron outputs of the same 16, judged on 16 other training questions (probe)."""
    t = tdata(child); X = torch.tensor(padded(child, D)); Y = torch.tensor(t["Y"])
    rng = np.random.RandomState(seed * 13 + 5); p = rng.permutation(tr)
    a, b = p[:16], p[16:32] if len(p) >= 32 else p[:16]
    with torch.no_grad():
        copy = bce(net.out(X[a], ids), Y[a]).item()
        H = torch.tanh(X @ net.W.T + net.b)
    k = len(ids); Wp = torch.zeros(k, net.n, requires_grad=True); bp = torch.zeros(k, requires_grad=True)
    o = torch.optim.Adam([Wp, bp], lr=0.1)
    for _ in range(5):
        o.zero_grad(); bce(H[a] @ Wp.T + bp, Y[a]).backward(); o.step()
    with torch.no_grad(): probe = bce(H[b] @ Wp.T + bp, Y[b]).item()
    return copy, probe


def life(child, prior, seed, order, later=L_TASKS, relearn=True):
    """prior: list of task names taught first (each on all its questions). Returns the record of one network's life."""
    D, slots, S, private = layout(order)
    net = Net(D, S, seed)
    rec = dict(prior=prior, prior_E=[], prior_ok=[])
    for p in prior:
        t = tdata(p); r = learn(net, torch.tensor(padded(p, D)), torch.tensor(t["Y"]), slots[p])
        rec["prior_E"].append(r["E"]); rec["prior_ok"].append(r["ok"])
    t = tdata(child); tr, ho = split(child, seed)
    Xall = torch.tensor(padded(child, D)); Yall = torch.tensor(t["Y"]); ids = slots[child]
    rec["head_start_acc"] = right_share(net, Xall, Yall, ids)               # share of all the child's questions right before it is shown
    rec["copy_loss"], rec["probe_loss"] = quick_test(net, child, D, ids, tr, seed)
    c0 = net.compute
    r = learn(net, Xall[tr], Yall[tr], ids)
    rec.update(ok=r["ok"], steps=r["steps"], E=r["E"], grown=r["grown"], child_compute=net.compute - c0, hidden_after=net.n)
    rec["train_acc"] = right_share(net, Xall[tr], Yall[tr], ids)
    rec["heldback_acc"] = right_share(net, Xall[ho], Yall[ho], ids) if len(ho) else None
    ans = t["ans"]; vals, cnt = np.unique(ans[tr], return_counts=True); common = vals[cnt.argmax()]
    rec["commonest_share"] = float((ans[ho] == common).mean()) if len(ho) else None
    rec["n_train"] = int(len(tr)); rec["n_hold"] = int(len(ho)); rec["private_slots"] = private[child]
    if later:
        rec["later_ok"] = []
        for l in later:
            tl = tdata(l); rl = learn(net, torch.tensor(padded(l, D)), torch.tensor(tl["Y"]), slots[l], max_steps=1500); rec["later_ok"].append(rl["ok"])
        rec["durability"] = right_share(net, Xall[tr], Yall[tr], ids)
        rec["durability_hold"] = right_share(net, Xall[ho], Yall[ho], ids) if len(ho) else None
        if relearn:
            ra = learn(net, Xall[tr], Yall[tr], ids)
            rec["E_again"] = ra["E"]; rec["again_ok"] = ra["ok"]
            rec["relearn_saving"] = (1 - ra["E"] / r["E"]) if (r["ok"] and r["E"] > 0) else None
    rec["compute_total"] = net.compute
    return rec
