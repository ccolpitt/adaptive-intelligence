"""shared-io: one fixed input set and ONE shared yes/no output node for many tasks.

PROTOCOL (written down once, used by every experiment here)
  Input channels (fixed for every task, every arm):
    question channel "logic bits": 3 nodes, codes +1 (true) / -1 (false); a task that has
        only two inputs puts 0 on the third node (0 = absent).
    question channel "numbers" (only in the two-skill experiment): 6 nodes, two small
        whole numbers 0..3, each as a 3-node thermometer code (+1 for "at least 1/2/3"
        else -1); 0 on all six nodes when the task is a logic task.
    instruction channel (only the arms that use it): names the task (see arms).
  Output channel "yes/no": ONE node, a logit. Answer is yes if logit > 0. Loss is
    cross-entropy (binary) on that logit. Targets are the truth values.
  Hidden layer: H hidden nodes, tanh activation, each reads every question input node.
    (One hidden layer: hidden-reads-hidden is allowed by ROUND4 but not needed here.)
  No output bias anywhere (the bias of a shared output would be shared state).

ARMS (how the network is told which task it is doing)
  sep     control: one output node PER TASK (T outputs); the question channel only.
  inputs  the task as T extra input nodes (one-hot), added to the hidden nodes' totals.
  gate    the task as a learned number per hidden node: hidden output is multiplied by
          sigmoid(g[task, node]).
  gates   as gate but the multiplier is tanh (can be negative: it can flip a node's sign).
  vectors as vector but the multiplier is tanh(...) (can be negative).
  vector  a learned vector z[task] (k numbers) and a learned vector e[node] (k numbers);
          multiplier = sigmoid(e[node] . z[task] + theta[node]).

WORK (wiki/Formal definitions.md section 4), counted by this file
  compute C: one count per connection use (one multiply-add) actually performed. A hidden
    node whose multiplier is <= 0.5 for the task counts as switched off: it costs nothing.
    An input node whose value is 0 costs nothing. Training step = forward + backward
    = 3 x the forward count. The accuracy check reuses the training forward pass (free).
    Gate computation for the vector arm: H*k per (task, step), cached across questions.
  memory M: number of stored parameters (Adam's two extra numbers per parameter would
    multiply every arm by the same 3, so they are left out of the ratios).
  Work = 0.6 C/C_ref + 0.4 M/M_ref against the 'sep' arm of the same experiment.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch

torch.set_num_threads(1)
HID = 32
K = 8


# ---------------------------------------------------------------- tasks
def _tt(n, f):
    return tuple(int(f(*bits)) for bits in itertools.product([0, 1], repeat=n))


NAMED2 = {
    "and": lambda a, b: a and b, "or": lambda a, b: a or b,
    "same": lambda a, b: a == b, "different": lambda a, b: a != b,
    "nand": lambda a, b: not (a and b), "nor": lambda a, b: not (a or b),
    "a_and_not_b": lambda a, b: a and not b, "implies": lambda a, b: (not a) or b,
}
NAMED3 = {
    "and3": lambda a, b, c: a and b and c, "or3": lambda a, b, c: a or b or c,
    "parity3": lambda a, b, c: (a + b + c) % 2, "majority3": lambda a, b, c: a + b + c >= 2,
    "mux": lambda a, b, c: b if a else c, "a_and_b_or_c": lambda a, b, c: a and (b or c),
    "xor_or_c": lambda a, b, c: (a != b) or c, "all_equal3": lambda a, b, c: a == b == c,
}


class T:
    def __init__(self, name, n, table, skill="logic"):
        self.name, self.n, self.table, self.skill = name, n, tuple(table), skill


def named_tasks():
    out = [T(k, 2, _tt(2, f)) for k, f in NAMED2.items()]
    out += [T(k, 3, _tt(3, f)) for k, f in NAMED3.items()]
    return out


TASKS16 = named_tasks()
TASKS8 = [t for t in TASKS16 if t.name in
          ("and", "or", "same", "different", "and3", "or3", "parity3", "majority3")]


def pool_tasks():
    """Pool for the mastery test: all 16 two-input functions + 24 fixed random 3-input ones."""
    pool = [T(f"f2_{i:04b}", 2, [(i >> j) & 1 for j in range(4)]) for i in range(16)]
    rng = np.random.default_rng(999)
    seen = set()
    while len(seen) < 24:
        tab = tuple(int(v) for v in rng.integers(0, 2, 8))
        if 0 < sum(tab) < 8:
            seen.add(tab)
    pool += [T(f"f3_{''.join(map(str, tab))}", 3, tab) for tab in sorted(seen)]
    return pool


def struct_tasks():
    """A structured family: a base function of three bits, applied after negating some of the inputs.
    4 base functions x 8 negation patterns = 32 tasks (duplicates removed). A new task is a new
    combination of a known base function and a known negation pattern."""
    base = {"and3": lambda a, b, c: a and b and c, "or3": lambda a, b, c: a or b or c,
            "majority3": lambda a, b, c: a + b + c >= 2, "mux": lambda a, b, c: b if a else c}
    out, seen = [], set()
    for g, f in base.items():
        for flips in itertools.product([0, 1], repeat=3):
            tab = _tt(3, lambda a, b, c: f(a ^ flips[0], b ^ flips[1], c ^ flips[2]))
            if tab in seen: continue
            seen.add(tab)
            out.append(T(f"{g}_{''.join(map(str, flips))}", 3, tab))
    return out


def number_tasks():
    """Yes/no tasks on two numbers 0..3 (the second skill)."""
    f = {
        "equal": lambda a, b: a == b, "less": lambda a, b: a < b, "greater": lambda a, b: a > b,
        "less_or_equal": lambda a, b: a <= b, "greater_or_equal": lambda a, b: a >= b,
        "not_equal": lambda a, b: a != b, "differ_by_one": lambda a, b: abs(a - b) == 1,
        "sum_even": lambda a, b: (a + b) % 2 == 0,
    }
    out = []
    for k, g in f.items():
        tab = [int(g(a, b)) for a in range(4) for b in range(4)]
        out.append(T(k, 4, tab, skill="number"))   # n=4 marks "two numbers, 16 questions"
    return out


def _therm(v):
    return [1.0 if v >= j else -1.0 for j in (1, 2, 3)]


def questions(task):
    """Return (X, y): X has 9 columns = 3 logic nodes + 6 number nodes."""
    xs, ys = [], []
    if task.skill == "logic":
        for i, bits in enumerate(itertools.product([0, 1], repeat=task.n)):
            row = [2.0 * b - 1 for b in bits] + [0.0] * (3 - task.n) + [0.0] * 6
            xs.append(row)
            ys.append(task.table[i])
    else:
        i = 0
        for a in range(4):
            for b in range(4):
                xs.append([0.0] * 3 + _therm(a) + _therm(b))
                ys.append(task.table[i])
                i += 1
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def pack(tasks):
    X, Y, I, W = [], [], [], []
    for ti, t in enumerate(tasks):
        x, y = questions(t)
        X.append(x); Y.append(y); I.append(np.full(len(y), ti)); W.append(np.full(len(y), 1.0 / len(y)))
    return (torch.tensor(np.concatenate(X)), torch.tensor(np.concatenate(Y)),
            torch.tensor(np.concatenate(I)), torch.tensor(np.concatenate(W), dtype=torch.float32))


# ---------------------------------------------------------------- model
class Net:
    def __init__(self, arm, n_tasks, seed, hid=HID, k=K, theta0=0.0, d_in=9):
        g = torch.Generator().manual_seed(seed)
        self.arm, self.T, self.H, self.k, self.d_in = arm, n_tasks, hid, k, d_in
        r = lambda *s, sc=1.0: (torch.randn(*s, generator=g) * sc)
        din = d_in + (n_tasks if arm == "inputs" else 0)
        self.p = {"W1": r(din, hid, sc=1.0 / math.sqrt(3)), "b1": torch.zeros(hid)}
        if arm == "sep":
            self.p["W2"] = r(hid, n_tasks, sc=1.0 / math.sqrt(hid))
        else:
            self.p["W2"] = r(hid, 1, sc=1.0 / math.sqrt(hid))
        if arm in ("gate", "gates", "hgate", "hgates"):
            self.p["G"] = r(n_tasks, hid, sc=0.1) + theta0
        if arm in ("vector", "vectors"):
            self.p["E"] = r(hid, k, sc=1.0 / math.sqrt(k))
            self.p["Z"] = r(n_tasks, k, sc=1.0)
            self.p["th"] = torch.full((hid,), float(theta0))
        for v in self.p.values():
            v.requires_grad_(True)

    def n_params(self, only=None):
        return sum(v.numel() for n, v in self.p.items() if only is None or n in only)

    def gates(self, tid):
        """Multiplier per (question, hidden node)."""
        a = self.arm
        if a == "gate":
            return torch.sigmoid(self.p["G"])[tid]
        if a == "gates":
            return torch.tanh(self.p["G"])[tid]
        if a == "hgate":     # exactly 0 or 1 in the forward pass; gradient passes straight through to the gate number
            sg = torch.sigmoid(self.p["G"])[tid]
            return (sg > 0.5).float() + sg - sg.detach()
        if a == "hgates":    # exactly -1, 0 or +1 in the forward pass
            t = torch.tanh(self.p["G"])[tid]
            return ((t.abs() > 0.5).float() * torch.sign(t)).detach() + t - t.detach()
        if a == "vector":
            return torch.sigmoid(self.p["Z"][tid] @ self.p["E"].T + self.p["th"])
        if a == "vectors":
            return torch.tanh(self.p["Z"][tid] @ self.p["E"].T + self.p["th"])
        return None

    def forward(self, X, tid, hard=False):
        if self.arm == "inputs":
            X = torch.cat([X, torch.nn.functional.one_hot(tid, self.T).float()], 1)
        h = torch.tanh(X @ self.p["W1"] + self.p["b1"])
        gm = self.gates(tid)
        if gm is not None:
            if hard:
                gm = (gm.abs() > 0.5).float() * (1.0 if self.arm in ("gate", "vector", "hgate") else torch.sign(gm))
            h = h * gm
        if self.arm == "sep":
            out = (h @ self.p["W2"]).gather(1, tid[:, None])[:, 0]
        else:
            out = (h @ self.p["W2"])[:, 0]
        return out, gm

    # --- compute accounting: connection uses for one forward pass over the given questions
    def fwd_count(self, X, tid, gm):
        nnz = (X != 0).sum(1).float()
        if self.arm == "inputs":
            nnz = nnz + 1
        if gm is None:
            on = torch.ones(len(tid), self.H)
        else:
            on = (gm.abs() > 0.5).float()
        per_q = (on * (nnz[:, None] + 1.0)).sum(1)       # hidden reads + output read
        if gm is not None:
            per_q = per_q + on.sum(1)                    # the multiplication by the gate
        return float(per_q.sum())

    def gate_cost(self, tid):
        return self.H * self.k * len(torch.unique(tid)) if self.arm in ("vector", "vectors") else 0.0


def bce(out, y, w):
    return (torch.nn.functional.binary_cross_entropy_with_logits(out, y, reduction="none") * w).sum()


def task_acc(out, y, tid, n_tasks):
    ok = ((out > 0).float() == y).float()
    acc = torch.zeros(n_tasks).index_add_(0, tid, ok) / torch.bincount(tid, minlength=n_tasks).float()
    return acc


def train(net, X, Y, tid, w, only=None, max_steps=4000, lr=0.05, sparsity=0.0, tasks_in_play=None,
          stop_all=True, frozen_nodes=None):
    """Full-batch Adam on the given questions. Returns dict(steps, compute, learned, acc).
    only: names of parameters that may change (others stay fixed).
    frozen_nodes: boolean mask over hidden nodes whose W1, b1, W2 stay fixed.
    sparsity: weight of a penalty on the mean multiplier (a push to switch nodes off)."""
    names = list(net.p) if only is None else list(only)
    opt = torch.optim.Adam([net.p[n] for n in names], lr=lr)
    compute, steps = 0.0, 0
    acc = None
    nT = net.T
    for step in range(1, max_steps + 1):
        out, gm = net.forward(X, tid)
        acc = task_acc(out.detach(), Y, tid, nT)
        present = torch.unique(tid)
        if gm is not None:      # "learned" means: right with switched-off nodes truly off
            with torch.no_grad():
                oh, gh = net.forward(X, tid, hard=True)
            acc = task_acc(oh, Y, tid, nT)
            compute += net.fwd_count(X, tid, gh)
        if bool((acc[present] == 1).all()):
            break
        loss = bce(out, Y, w) / len(present)
        if sparsity and gm is not None:
            loss = loss + sparsity * gm.abs().mean()
        compute += 3 * net.fwd_count(X, tid, gm.detach() if gm is not None else None) + net.gate_cost(tid)
        opt.zero_grad()
        loss.backward()
        if frozen_nodes is not None:
            net.p["W1"].grad[:, frozen_nodes] = 0
            net.p["b1"].grad[frozen_nodes] = 0
            if net.arm != "sep":
                net.p["W2"].grad[frozen_nodes] = 0
        opt.step()
        steps = step
    return {"steps": steps, "compute": compute, "acc": acc}


def evaluate(net, X, Y, tid, hard=False):
    with torch.no_grad():
        out, gm = net.forward(X, tid, hard=hard)
        return task_acc(out, Y, tid, net.T), gm


def firing_share(net, tid_all):
    """Per task: share of hidden nodes with |multiplier| > 0.5."""
    with torch.no_grad():
        tid = torch.arange(net.T)
        gm = net.gates(tid)
        if gm is None:
            return np.ones(net.T)
        return (gm.abs() > 0.5).float().mean(1).numpy()
