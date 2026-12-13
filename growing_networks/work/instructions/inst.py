"""instructions (round five): my own code for zero-shot mastery of a skill from a structured instruction.

PROTOCOL (one fixed set of inputs and ONE shared yes/no output for every task)
  Question channel, 10 nodes: 4 logic bits (+1 true, -1 false, 0 absent) and 6 number nodes
      (two numbers 0..3, each a 3-node thermometer, +1/-1; 0 when the task is a logic task).
  Instruction channel (only for the arms that use it): a vector of +1/-1 (0 = part not used by this skill).
  Hidden layer: H tanh nodes reading the question channel. Output: one logit, no bias. Loss: binary cross-entropy,
      every task weighted equally. Optimiser: Adam, full batch, learning rate 0.1, at most `steps` steps, stopping
      when every trained task is answered completely right with the hard (-1/0/+1) gates.
ARMS (how the instruction becomes a multiplier on each hidden node)
  direct  gate_v = tanh(E_v . c + th_v)                  (round four's 'igates': one learned weight row per node)
  input   no gate; the instruction is appended to the question inputs   (control, an input can only add)
  key     z = tanh(Wz c + bz) (k numbers, the task's vector, computed from the instruction by a small learned map)
          gate_v = tanh(e_v . z + th_v)                  (e_v = the neuron's own learned vector of k numbers)
  keymlp  as key but z = Wz2 tanh(Wz1 c) (a hidden layer of 16 in the map)
  free    z_task is a free learned vector (cannot answer a task it never saw); gate as in key
WORK: compute = connection uses actually performed (a hidden node whose |gate| <= 0.5 is switched off and costs
  nothing; a training step costs 3 times a forward pass; the hard check each step is counted; gate computation
  counted). Memory = stored numbers. Same bookkeeping for every arm.
"""
from __future__ import annotations
import itertools, json, math, sys
from pathlib import Path
import numpy as np, torch

torch.set_num_threads(1)
D_IN = 10


class Task:
    def __init__(self, name, skill, code, X, y, meta=None):
        self.name, self.skill, self.code, self.X, self.y, self.meta = name, skill, np.array(code, dtype=np.float32), np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), meta or {}


# ------------------------------------------------------------------ families
BASES3 = {"and3": lambda a, b, c: a and b and c, "or3": lambda a, b, c: a or b or c,
          "majority3": lambda a, b, c: a + b + c >= 2, "mux": lambda a, b, c: b if a else c}
BASES4 = {"and4": lambda a, b, c, d: a and b and c and d, "ge2": lambda a, b, c, d: a + b + c + d >= 2,
          "andor": lambda a, b, c, d: (a and b) or (c and d), "xoror": lambda a, b, c, d: (a != b) or (c and d),
          "mux4": lambda a, b, c, d: b if a else (c and d)}


def _pm(b): return 1.0 if b else -1.0


def logic_family(bases, n_in, out_flip, width):
    """Tasks 'base, flips of inputs, optional flip of the answer'. Code: one-hot of base (+-1), flips (+-1), answer flip (+-1)."""
    names = list(bases)
    out, seen = [], set()
    for g in names:
        for flips in itertools.product([0, 1], repeat=n_in):
            for of in ([0, 1] if out_flip else [0]):
                rows, ys = [], []
                for bits in itertools.product([0, 1], repeat=n_in):
                    rows.append([2.0 * b - 1 for b in bits] + [0.0] * (4 - n_in) + [0.0] * 6)
                    ys.append(int(bases[g](*[b ^ f for b, f in zip(bits, flips)])) ^ of)
                tab = tuple(ys)
                if tab in seen: continue
                seen.add(tab)
                code = [_pm(g == b) for b in names] + [_pm(f) for f in flips] + ([_pm(of)] if out_flip else [])
                out.append(Task(f"{g}_{''.join(map(str, flips))}{'_n' if of else ''}", "logic", code + [0.0] * (width - len(code)), rows, ys, dict(base=g)))
    return out


def therm(v): return [_pm(v >= j) for j in (1, 2, 3)]


def number_family(width, offsets=range(-3, 4)):
    """Tasks on two numbers a, b in 0..3: a relation with an offset t, answer optionally flipped.
    equal: a == b + t; less: a < b + t; near: |a - (b + t)| <= 1; sum: a + b >= t + 3.
    Code: one-hot of the relation (4), offset as a 6-node thermometer (t >= -2 ... t >= 3), flip (1) = 11 nodes."""
    rels = {"eq": lambda a, b, t: a == b + t, "lt": lambda a, b, t: a < b + t, "near": lambda a, b, t: abs(a - (b + t)) <= 1, "sum": lambda a, b, t: a + b >= t + 3}
    out, seen = [], set()
    for r, f in rels.items():
        for off in offsets:
            for of in (0, 1):
                rows, ys = [], []
                for a in range(4):
                    for b in range(4):
                        rows.append([0.0] * 4 + therm(a) + therm(b)); ys.append(int(f(a, b, off)) ^ of)
                tab = tuple(ys)
                if tab in seen or sum(tab) in (0, 16): continue
                seen.add(tab)
                code = [_pm(r == x) for x in rels] + [_pm(off >= j) for j in range(-2, 4)] + [_pm(of)]
                out.append(Task(f"{r}_{off:+d}{'_n' if of else ''}", "number", [0.0] * (width - len(code)) + code, rows, ys, dict(base=r, off=off)))
    return out


def pack(tasks):
    X = np.concatenate([t.X for t in tasks]); Y = np.concatenate([t.y for t in tasks])
    I = np.concatenate([np.full(len(t.y), i) for i, t in enumerate(tasks)]); W = np.concatenate([np.full(len(t.y), 1.0 / len(t.y)) for t in tasks])
    return torch.tensor(X), torch.tensor(Y), torch.tensor(I), torch.tensor(W, dtype=torch.float32)


# ------------------------------------------------------------------ model
class Net:
    def __init__(self, arm, codes, seed, H=32, k=8, n_free=0, hid_map=16, hard_gate=True, n_parts=8, tau=1.0, a_sc=1.0):
        g = torch.Generator().manual_seed(seed)
        r = lambda *s, sc=1.0: torch.randn(*s, generator=g) * sc
        self.arm, self.H, self.k, self.hard_gate, self.tau = arm, H, k, hard_gate, tau
        self.C = torch.tensor(np.array(codes), dtype=torch.float32)   # (n_tasks, KI)
        KI = self.C.shape[1]; self.KI = KI
        din = D_IN + (KI if arm in ("input", "both") else 0)
        self.p = {"W1": r(din, H, sc=1 / 3 ** 0.5), "b1": torch.zeros(H), "W2": r(H, 1, sc=1 / H ** 0.5)}
        if arm in ("direct", "both"):
            self.p["E"] = r(H, KI, sc=0.3); self.p["th"] = torch.zeros(H)
        elif arm in ("key", "keymlp"):
            if arm == "key": self.p["Wz"] = r(KI, k, sc=1 / KI ** 0.5)
            else: self.p["Wz1"] = r(KI, hid_map, sc=1 / KI ** 0.5); self.p["Wz2"] = r(hid_map, k, sc=1 / hid_map ** 0.5)
            self.p["bz"] = torch.zeros(k); self.p["e"] = r(H, k, sc=1 / k ** 0.5 * 1.5); self.p["th"] = torch.zeros(H)
        elif arm == "free":
            self.p["Z"] = r(n_free, k, sc=1.0); self.p["e"] = r(H, k, sc=1 / k ** 0.5); self.p["th"] = torch.zeros(H)
        elif arm == "parts":    # each task's vector = a softmax-weighted sum of n_parts learned part vectors (the task chooses its mixture)
            self.p["A"] = r(n_free, n_parts, sc=a_sc); self.p["P"] = r(n_parts, k, sc=1.0); self.p["e"] = r(H, k, sc=1 / k ** 0.5); self.p["th"] = torch.zeros(H)
        for v in self.p.values(): v.requires_grad_(True)

    def n_params(self, only=None): return sum(v.numel() for n, v in self.p.items() if only is None or n in only)

    def task_vec(self, tid):
        a = self.arm
        if a == "key": return torch.tanh(self.C[tid] @ self.p["Wz"] + self.p["bz"])
        if a == "keymlp": return torch.tanh(torch.tanh(self.C[tid] @ self.p["Wz1"]) @ self.p["Wz2"] + self.p["bz"])
        if a == "free": return self.p["Z"][tid]
        if a == "parts": return torch.softmax(self.p["A"][tid] / self.tau, 1) @ self.p["P"]
        return None

    def gates(self, tid):
        a = self.arm
        if a in ("direct", "both"): t = torch.tanh(self.C[tid] @ self.p["E"].T + self.p["th"])
        elif a in ("key", "keymlp", "free", "parts"): t = torch.tanh(self.task_vec(tid) @ self.p["e"].T + self.p["th"])
        else: return None
        return ((t.abs() > 0.5).float() * torch.sign(t)).detach() + t - t.detach() if getattr(self, "hard_gate", True) else t

    def forward(self, X, tid, hard=False):
        if self.arm in ("input", "both"): X = torch.cat([X, self.C[tid]], 1)
        h = torch.tanh(X @ self.p["W1"] + self.p["b1"])
        gm = self.gates(tid)
        if gm is not None:
            if hard: gm = (gm.abs() > 0.5).float() * torch.sign(gm)
            h = h * gm
        return (h @ self.p["W2"])[:, 0], gm

    def fwd_count(self, X, tid, gm):
        nnz = (X != 0).sum(1).float() + (self.KI if self.arm in ("input", "both") else 0)
        on = torch.ones(len(tid), self.H) if gm is None else (gm.abs() > 0.5).float()
        per_q = (on * (nnz[:, None] + 1.0)).sum(1)
        if gm is not None: per_q = per_q + on.sum(1)
        return float(per_q.sum())

    def gate_cost(self, tid):
        n = len(torch.unique(tid))
        if self.arm in ("direct", "both"): return float(self.H * self.KI * n)
        if self.arm == "key": return float((self.KI * self.k + self.H * self.k) * n)
        if self.arm == "keymlp": return float((self.KI * 16 + 16 * self.k + self.H * self.k) * n)
        if self.arm in ("free", "parts"): return float(self.H * self.k * n)
        return 0.0


def bce(out, y, w): return (torch.nn.functional.binary_cross_entropy_with_logits(out, y, reduction="none") * w).sum()


def task_acc(out, y, tid, n):
    ok = ((out > 0).float() == y).float()
    return torch.zeros(n).index_add_(0, tid, ok) / torch.bincount(tid, minlength=n).float().clamp(min=1)


def train(net, X, Y, tid, w, n_tasks, steps=2000, lr=0.1, only=None, idx_present=None, min_steps=0, wd=0.0):
    names = list(net.p) if only is None else list(only)
    opt = torch.optim.Adam([net.p[n] for n in names], lr=lr)
    present = torch.unique(tid); compute = 0.0; used = 0; acc = None
    for step in range(1, steps + 1):
        out, gm = net.forward(X, tid)
        if gm is not None:
            with torch.no_grad(): oh, gh = net.forward(X, tid, hard=True)
            acc = task_acc(oh, Y, tid, n_tasks); compute += net.fwd_count(X, tid, gh)
        else:
            acc = task_acc(out.detach(), Y, tid, n_tasks)
        if step > min_steps and bool((acc[present] == 1).all()): break
        loss = bce(out, Y, w) / len(present)
        if wd: loss = loss + wd * sum((v ** 2).sum() for v in net.p.values())
        compute += 3 * net.fwd_count(X, tid, gm.detach() if gm is not None else None) + net.gate_cost(tid)
        opt.zero_grad(); loss.backward(); opt.step(); used = step
    return dict(steps=used, compute=compute, acc=acc)


def evaluate(net, tasks_idx, tasks, hard=True):
    """accuracy per task for tasks (index into the net's code table)."""
    X, Y, tid, _ = pack(tasks); tid = tid + 0
    with torch.no_grad():
        out, gm = net.forward(X, torch.tensor(np.array(tasks_idx))[tid], hard=hard)
    pred = (out > 0).float(); res = []
    for j in range(len(tasks)):
        m = tid == j; res.append(float((pred[m] == Y[m]).float().mean()))
    return np.array(res)


def split(tasks, n_hold, seed, n_train=None, skill=None, by_base=None):
    rng = np.random.default_rng(1000 + seed); perm = rng.permutation(len(tasks))
    ho = [tasks[i] for i in perm[:n_hold]]; rest = [tasks[i] for i in perm[n_hold:]]
    return ho, rest[:n_train] if n_train else rest


def baselines(tr, ho):
    """majority answer of trained tasks per question position (only meaningful for same-shape tasks) and nearest-instruction copy."""
    out = []
    for t in ho:
        same = [s for s in tr if s.X.shape == t.X.shape and s.skill == t.skill]
        if not same: out.append((0.5, 0.5)); continue
        tab = np.array([s.y for s in same]); maj = (tab.mean(0) > 0.5).astype(float)
        nn = same[int(np.argmin([np.abs(s.code - t.code).sum() for s in same]))]
        out.append((float(np.mean(maj == t.y)), float(np.mean(nn.y == t.y))))
    o = np.array(out); return float(o[:, 0].mean()), float(o[:, 1].mean())


def run_zero_shot(arm, tr, ho, seed, H=32, k=8, steps=2000, lr=0.1, hard_gate=True, min_steps=0, wd=0.0, **kw):
    order = tr + ho
    net = Net(arm, [t.code for t in order], seed, H=H, k=k, hard_gate=hard_gate, **kw)
    X, Y, tid, w = pack(tr)
    r = train(net, X, Y, tid, w, len(order), steps=steps, lr=lr, min_steps=min_steps, wd=wd)
    per = evaluate(net, list(range(len(tr), len(order))), ho)
    maj, nn = baselines(tr, ho)
    fire = float((net.gates(torch.arange(len(order))) .abs() > 0.5).float().mean()) if net.gates(torch.arange(1)) is not None else 1.0
    return dict(arm=arm, seed=seed, H=H, k=k, n_train=len(tr), n_hold=len(ho), train_learned=int((r["acc"][:len(tr)] == 1).sum()), steps=r["steps"],
                compute=r["compute"], memory=net.n_params(), fire=fire, heldout_acc=float(per.mean()), heldout_exact=int((per == 1).sum()),
                heldout_exact_share=float((per == 1).mean()), maj=maj, nn=nn), net, order, per
