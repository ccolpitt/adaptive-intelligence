"""ql.py (20261216, agent `qualities`, round twelve): a measuring kit for the six qualities of learning
(wiki/Formal definitions.md, section 2a) and the world-model score, plus task sets and ways of teaching.

Words (same as the wiki): a question is one input with its right answer; a task is a complete list of questions;
E = exposures to learn = the number of full passes over the task's training questions until every one is answered right
(each training step shows every training question once). Held-back = a third of each task's questions kept out of training.
Nothing here writes outside growing_networks/work/qualities/.
"""
from __future__ import annotations
import os, sys, copy, math, json, time
import numpy as np
import torch

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../taskbank"))
import bank  # read-only import (bank.py writes nothing)

# ------------------------------------------------------------------------------------------ task sets
# slot = (name, kind, lo, hi); kind 'num' (a number, coded three ways), 'cat' (an operator: always one input per value), 'bit'
# task = (bank name, [slot index for each field of the bank task], [words of the instruction])
# The instruction describes the task (which slots it reads and which operations it does); it is not a bare task number.


def _num(n): return [(c, "num", 0, 3) for c in n]


SETS = {
    "arith": dict(
        slots=_num("abcd"),
        tasks={"n_add": ("n_add", [0, 1], ["add"]), "add3": ("add3", [0, 1, 2], ["add"]), "add4": ("add4", [0, 1, 2, 3], ["add"]),
               "addsub": ("addsub", [0, 1, 2], ["add", "sub"]), "sub3": ("sub3", [0, 1, 2], ["sub"]),
               "max3": ("max3", [0, 1, 2], ["max"]), "equal3": ("equal3", [0, 1, 2], ["same", "yesno"])},
        A=["n_add", "add3"], T="add4", Bsame=["addsub", "sub3"], Bother=["max3", "equal3"],
        w=lambda q: q[0] + q[1] + q[2], w_name="the sum of the first three numbers (a+b+c) inside a+b+c+d"),
    "count": dict(
        slots=[(f"x{i}", "bit", 0, 1) for i in range(1, 7)],
        tasks={"count3": ("count3", [0, 1, 2], ["count"]), "count4": ("count4", [0, 1, 2, 3], ["count"]), "count6": ("count6", [0, 1, 2, 3, 4, 5], ["count"]),
               "majority5": ("majority5", [0, 1, 2, 3, 4], ["count", "yesno"]), "parity4": ("parity4", [0, 1, 2, 3], ["parity", "yesno"]),
               "count5": ("count5", [0, 1, 2, 3, 4], ["count"]), "parity6": ("parity6", [0, 1, 2, 3, 4, 5], ["parity", "yesno"])},
        A=["count3", "count4"], T="count6", Bsame=["count5", "majority5"], Bother=["parity4", "parity6"],
        w=lambda q: q[0] + q[1] + q[2] + q[3], w_name="the number of switches on among the first four, inside the count of six"),
    "grid": dict(
        slots=[(f"p{i}", "bit", 0, 1) for i in range(1, 7)],
        tasks={"strip1": ("count3", [0, 1, 2], ["count", "strip1"]), "strip2": ("count3", [3, 4, 5], ["count", "strip2"]),
               "lit_less": ("lit_less", [0, 1, 2, 3, 4, 5], ["count", "compare", "yesno"]),
               "lit_diff": ("lit_diff", [0, 1, 2, 3, 4, 5], ["count", "sub"]),
               "lit_equal": (None, [0, 1, 2, 3, 4, 5], ["count", "same", "yesno"]),
               "par4_s": ("parity4", [0, 1, 2, 3], ["parity", "yesno"]), "par_s2": ("parity3", [3, 4, 5], ["parity", "yesno", "strip2"])},
        A=["strip1", "strip2"], T="lit_less", Bsame=["lit_diff", "lit_equal"], Bother=["par4_s", "par_s2"],
        w=lambda q: (q[0] + q[1] + q[2], q[3] + q[4] + q[5]), w_name="the number of lit cells in each strip (two quantities)"),
    "bracket": dict(
        slots=[("a", "num", 0, 3), ("o1", "cat", 0, 2), ("b", "num", 0, 3), ("o2", "cat", 0, 2), ("c", "num", 0, 3)],
        tasks={"B1": ("B1", [0, 1, 2], ["inner"]), "B2": ("B2", [0, 1, 2, 3, 4], ["inner", "then"]),
               "right3": ("right3", [0, 1, 2, 3, 4], ["right", "then"]), "precedence3": ("precedence3", [0, 1, 2, 3, 4], ["precedence"]),
               "c_all_ops": ("c_all_ops", [0, 1, 2], ["calc"]), "n_mul": ("n_mul", [0, 2], ["mul"])},
        A=["B1"], T="B2", Bsame=["right3", "precedence3"], Bother=["c_all_ops", "n_mul"],
        w=lambda q: {0: q[0] + q[2], 1: q[0] - q[2], 2: q[0] * q[2]}[q[1]], w_name="the value of the bracket (a op1 b) inside (a op1 b) op2 c"),
}


def _questions(setname, tname):
    S = SETS[setname]
    bname, idx, ops = S["tasks"][tname]
    ns = len(S["slots"])
    if bname is None:  # lit_equal: true by its definition, the two strips light the same number of cells (checked by test)
        out = []
        for ins in bank.get("lit_less").questions:
            q = ins[0]
            out.append((q, bool(sum(q[:3]) == sum(q[3:]))))
        qs = out
    else:
        qs = [(tuple(q), a) for q, a in bank.get(bname).questions]
    res = []
    for q, a in qs:
        full = [0] * ns
        for k, i in enumerate(idx):
            full[i] = q[k]
        res.append((tuple(full), int(a) if isinstance(a, (bool, np.bool_)) else a, tuple(q)))
    return res


class World:
    """One task set coded one way. coding: 'ordered' (the ordered code of findings L3, N5), 'scalar' (one value on one input), 'onehot'."""

    def __init__(self, setname, coding="ordered", seed=0):
        self.name, self.coding, S = setname, coding, SETS[setname]
        self.S = S
        self.slots = S["slots"]
        words = sorted({w for t in S["tasks"].values() for w in t[2]})
        self.words = words
        self.tasks = {}
        allans = set()
        for t in S["tasks"]:
            qs = _questions(setname, t)
            self.tasks[t] = qs
            allans |= {a for _, a, _ in qs}
        self.amin, self.amax = int(min(allans)), int(max(allans))
        self.V = self.amax - self.amin + 1
        self.wq = {}
        # slot widths
        self.width = []
        for (n, kind, lo, hi) in self.slots:
            if kind == "bit": self.width.append(1)
            elif kind == "cat" or coding == "onehot": self.width.append(hi - lo + 1)
            elif coding == "scalar": self.width.append(1)
            else: self.width.append(hi - lo)
        self.D = sum(self.width) + len(self.slots) + len(words)
        self.data = {}
        self.split_seed = None
        self.set_seed(seed)

    def code(self, tname, full):
        bname, idx, ops = self.S["tasks"][tname]
        v = []
        for k, (n, kind, lo, hi) in enumerate(self.slots):
            used = k in idx
            x = full[k]
            if kind == "bit":
                v += [(1.0 if x else -1.0) if used else 0.0]
            elif kind == "cat" or self.coding == "onehot":
                v += [(1.0 if x == lo + j else 0.0) if used else 0.0 for j in range(hi - lo + 1)]
            elif self.coding == "scalar":
                v += [(2.0 * (x - lo) / (hi - lo) - 1.0) if used else 0.0]
            else:
                v += [(1.0 if x > lo + j else -1.0) if used else 0.0 for j in range(hi - lo)]
        v += [1.0 if k in idx else 0.0 for k in range(len(self.slots))]
        v += [1.0 if w in ops else 0.0 for w in self.words]
        return v

    def set_seed(self, seed):
        """Fix the train / held-back split (two thirds / one third) of every task for this seed."""
        self.split_seed = seed
        self.data = {}
        for ti, t in enumerate(self.tasks):
            qs = self.tasks[t]
            X = torch.tensor([self.code(t, f) for f, a, q in qs], dtype=torch.float32)
            y = torch.tensor([int(a) - self.amin for f, a, q in qs], dtype=torch.long)
            n = len(qs)
            p = np.random.default_rng(seed * 1000 + ti).permutation(n)
            k = int(round(n / 3))
            he, tr = np.sort(p[:k]), np.sort(p[k:])
            d = dict(X=X, y=y, tr=torch.tensor(tr), he=torch.tensor(he), n=n)
            # world quantity (only for the target task), as class indices
            d["common_he"] = float((y[he] == torch.bincount(y[tr], minlength=self.V).argmax()).float().mean())
            self.data[t] = d

    def wquantity(self):
        """The true quantity behind the target task, as an integer class per question (list of columns)."""
        T = self.S["T"]
        qs = self.tasks[T]
        ws = [self.S["w"](q) for f, a, q in qs]
        if not isinstance(ws[0], tuple): ws = [(w,) for w in ws]
        cols = []
        for j in range(len(ws[0])):
            vals = np.array([w[j] for w in ws]); cols.append(vals - vals.min())
        return cols


# ------------------------------------------------------------------------------------------ the network
class Net(torch.nn.Module):
    """One hidden layer of tanh neurons; H slots, `alive` says which are switched on (a grown network starts with one).
    Output: V answer neurons (softmax). Optional second output group for a true inner quantity (own way 'aux')."""

    def __init__(self, D, V, H, alive0, Va=0, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.W1 = torch.nn.Parameter(torch.randn(D, H, generator=g) * (1.0 / math.sqrt(D)) * 1.5)
        self.b1 = torch.nn.Parameter(torch.zeros(H))
        self.W2 = torch.nn.Parameter(torch.randn(H, V, generator=g) * 0.3)
        self.b2 = torch.nn.Parameter(torch.zeros(V))
        self.Wa = torch.nn.Parameter(torch.randn(H, max(Va, 1), generator=g) * 0.3)
        self.ba = torch.nn.Parameter(torch.zeros(max(Va, 1)))
        self.register_buffer("alive", torch.zeros(H)); self.alive[:alive0] = 1
        self.D, self.V, self.H, self.Va = D, V, H, Va

    def hidden(self, X):
        return torch.tanh(X @ self.W1 + self.b1) * self.alive

    def forward(self, X):
        h = self.hidden(X)
        return h @ self.W2 + self.b2

    def aux(self, X):
        return self.hidden(X) @ self.Wa + self.ba

    def nalive(self): return int(self.alive.sum())


def new_net(world, design, seed, Va=0):
    if design == "fixed8": return Net(world.D, world.V, 8, 8, Va, seed)     # a small fixed network, 8 hidden neurons
    if design.startswith("fixed"): return Net(world.D, world.V, 32, 32, Va, seed)  # 'fixed' and 'fixedwd': 32 hidden neurons
    return Net(world.D, world.V, 24, 1, Va, seed)  # grown from one neuron


def acc(net, X, y, idx=None):
    with torch.no_grad():
        if idx is not None: X, y = X[idx], y[idx]
        return float((net(X).argmax(1) == y).float().mean())


def train(net, world, tasks, design, cap, lr=0.01, aux=None, wd=0.0, wait=150, tmask=None, shuffle_seed=None, probe=None):
    """Teach `tasks` (a list of task names) together, full batch Adam on the training questions, until every training question of
    every task is answered right (checked on the same forward pass as the step; one step = one exposure of every question).
    design starting 'grown' adds one neuron when the loss has not fallen by 1 percent for `wait` steps. Returns a dict:
    steps (= exposures per question), learned, compute (multiplications and additions, counted as 3 x questions x live connections per step),
    n_questions (question showings in all). `shuffle_seed`: control only, teaches the answers shuffled among the questions."""
    X = torch.cat([world.data[t]["X"][world.data[t]["tr"]] for t in tasks])
    y = torch.cat([world.data[t]["y"][world.data[t]["tr"]] for t in tasks])
    if shuffle_seed is not None:  # CONTROL (thrown-away network, labelled): made-up answers
        g = torch.Generator().manual_seed(shuffle_seed); y = y[torch.randperm(len(y), generator=g)]
    ya = None
    if aux is not None:
        ya = torch.cat([aux[t][world.data[t]["tr"]] for t in tasks])
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    grow = design.startswith("grown")
    hist, last_add, comp = [], 0, 0
    steps, learned = 0, False
    nq = len(y)
    for s in range(1, cap + 1):
        opt.zero_grad()
        h = net.hidden(X)
        out = h @ net.W2 + net.b2
        loss = torch.nn.functional.cross_entropy(out, y)
        if ya is not None:
            loss = loss + torch.nn.functional.cross_entropy(h @ net.Wa + net.ba, ya)
        if wd > 0: loss = loss + 0.5 * wd * ((net.W1 ** 2) * net.alive).sum()
        ok = (out.argmax(1) == y)
        right = bool(ok.all())
        if probe is not None and not probe.get("done") and float(ok.float().mean()) >= 0.5:
            probe["done"] = True; probe["step"] = s; probe["net"] = copy.deepcopy(net)   # a snapshot when half the training questions are right
        comp += 3 * nq * net.nalive() * (net.D + net.V + 1)
        steps = s
        if right:
            learned = True; break
        loss.backward()
        opt.step()
        if grow:
            hist.append(float(loss))
            if s - last_add >= wait and net.nalive() < net.H and len(hist) > wait and hist[-1] > 0.99 * hist[-1 - wait]:
                with torch.no_grad():
                    k = net.nalive(); net.alive[k] = 1; net.W2[k] = torch.randn(net.V) * 0.1
                last_add = s
    return dict(steps=steps, learned=learned, compute=comp, n_questions=steps * nq)


# ------------------------------------------------------------------------------------------ the measures
def commonest_share(world, t): return world.data[t]["common_he"]


def held_back_accuracy(net, world, t):
    """G(T): share of held-back questions answered right (0 to 1)."""
    d = world.data[t]; return acc(net, d["X"], d["y"], d["he"])


def train_accuracy(net, world, t):
    d = world.data[t]; return acc(net, d["X"], d["y"], d["tr"])


def is_memorised(net, world, t):
    """Memorised: every training question right and G no more than 0.1 above the commonest-answer share."""
    return train_accuracy(net, world, t) == 1.0 and held_back_accuracy(net, world, t) <= commonest_share(world, t) + 0.1


def durability(net_after_later, world, t):
    """D: the share of the (training) questions of t still right after later tasks were taught with no practice of t."""
    return train_accuracy(net_after_later, world, t)


def relearning_saving(E_first, E_again):
    """R = 1 - E_again / E_first."""
    return 1.0 - E_again / max(E_first, 1)


def forward_help(E_after, E_scratch):
    """H = 1 - E(B after A) / E(B from nothing)."""
    return 1.0 - E_after / max(E_scratch, 1)


def head_start(net_after, net_fresh, world, b):
    """Z: share of all questions of b right before b is shown, minus the same for a network taught nothing."""
    d = world.data[b]
    return acc(net_after, d["X"], d["y"]) - acc(net_fresh, d["X"], d["y"])


def breadth(Hs): return float(np.mean(Hs)) if len(Hs) else float("nan")


def _reader_acc(Hm, col, seed, lam=1.0, folds=5):
    """A small reader: one layer (ridge least squares to one-hot targets). Five-fold cross-validated: each question is scored by a reader
    that was trained on the other four fifths, so no question is both read and trained on."""
    n = len(col)
    K = int(col.max()) + 1
    if K == 1: return 1.0
    p = np.random.default_rng(seed + 77).permutation(n)
    Z = np.hstack([Hm, np.ones((n, 1))])
    Y = np.eye(K)[col]
    right = 0
    for f in range(folds):
        te = p[f::folds]; tr = np.setdiff1d(p, te)
        A = Z[tr].T @ Z[tr] + lam * np.eye(Z.shape[1])
        Wr = np.linalg.solve(A, Z[tr].T @ Y[tr])
        right += int((np.argmax(Z[te] @ Wr, 1) == col[te]).sum())
    return right / n


def world_model_score(net, world, seed, fresh_net=None):
    """M: how well the true quantity w(q) behind the target task can be read from the hidden neurons by a small reader.
    Returns (M, M0, M_excess): M0 is the same reader on an untaught network with the same number of live neurons (proposed correction to section 2a)."""
    T = world.S["T"]
    d = world.data[T]
    cols = world.wquantity()
    with torch.no_grad():
        H = net.hidden(d["X"]).numpy()[:, net.alive.numpy() > 0]
        base = fresh_net if fresh_net is not None else new_net(world, "fixed", seed)
        base = copy.deepcopy(base); base.alive.zero_(); base.alive[:net.nalive()] = 1
        H0 = base.hidden(d["X"]).numpy()[:, :net.nalive()]
    M = float(np.mean([_reader_acc(H, c, seed) for c in cols]))
    M0 = float(np.mean([_reader_acc(H0, c, seed) for c in cols]))
    return M, M0, M - M0


def participation_ratio(net, world):
    """A cheap signal: effective number of directions the hidden activity uses on the target's questions."""
    d = world.data[world.S["T"]]
    with torch.no_grad():
        H = net.hidden(d["X"]).numpy()[:, net.alive.numpy() > 0]
    H = H - H.mean(0)
    ev = np.linalg.eigvalsh(H.T @ H / len(H)); ev = np.clip(ev, 0, None)
    return float(ev.sum() ** 2 / max((ev ** 2).sum(), 1e-12))
