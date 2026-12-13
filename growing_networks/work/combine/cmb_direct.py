"""combine (round five): one shared answer neuron + signed gate + open weights + mixed lessons, at a fixed size.

Network (numpy):
  question channel: 5 nodes, codes +1 / -1 (all 32 questions of a truth table on 5 inputs).
  instruction channel: the task's number. It is read by a gate row G[task, node] (one learned number
      per task and hidden node); the gate is g = tanh(G), so it can be negative (a "signed gate").
  hidden layer: H tanh nodes reading the 5 question nodes (one layer only; hidden-reads-hidden not used).
  answer: ONE shared output neuron, no bias, no direct input connection. logit(task, question) =
      sum_j e[task, j] * h_j(question) * Wo[j], with e = g if |g| > 0.5 else 0.
      A node with |g| <= 0.5 for a task is TRULY switched off for it (contributes nothing, costs nothing).
      In the backward pass the gate number G receives the gradient as if e were g (straight through), so
      a switched-off node can be switched back on by its gate only; its weights get no correction from a
      task that has it off (that is the "natural protection" of the brief, item 3).
  loss: cross-entropy on the logit, summed over the tasks in a step (each averaged over its 32 questions).
  optimiser: Adam, lr 0.05, state reset whenever the node set changes. A task is learned when all 32 answers
      are right (sign of the logit), computed with the switched-off nodes really off.

WORK (round-four definition, wiki/Formal definitions.md section 4, as in open_weights/ow.py):
  compute = multiply-adds performed. A forward pass for a batch of tasks costs 32*5 per hidden node that is
      on for at least one task in the batch (computed once, shared by the tasks), plus 32*2 (gate multiply and
      output read) per node that is on for each task. A training step adds 2x for the backward pass over the
      parts that can change. Tests, ablation checks, candidate nodes and pruning checks are all charged.
      Switched-off nodes cost nothing.
  memory  = stored numbers: input weights 5H, biases H, output weights H, gate rows G (one per task so far, H
      each), plus 2 Adam numbers per trainable number; the PEAK is reported.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "open_weights"))
import ow  # noqa: E402  (read-only import: task makers, the separate-output control and the Ledger)

N_IN, NQ, XS = ow.N_IN, ow.NQ, ow.XS
make_tasks = ow.make_tasks
sigmoid = ow.sigmoid
THR = 0.5   # a gate with |tanh(G)| <= THR is truly off


class Led(ow.Ledger):
    pass


class SNet:
    """As cmb.SNet, plus an optional DIRECT block: D = N_IN + 1 permanent columns (the 5 question nodes themselves and
    a constant 1) that the shared answer neuron reads through the same signed gates as it reads hidden nodes.
    Columns 0..D-1 are direct, columns D.. are hidden nodes. D = 0 reproduces cmb.SNet exactly."""

    def __init__(self, rng, led, T, cap=10 ** 9, lr=0.05, lam=0.0, old_init=0.0, on_init=1.0, direct=False):
        self.rng, self.led, self.T, self.cap, self.lr = rng, led, T, cap, lr
        self.lam, self.old_init, self.on_init = lam, old_init, on_init
        self.D = N_IN + 1 if direct else 0
        self.H = 0
        self.Wi = np.zeros((N_IN, 0))
        self.bi = np.zeros(0)
        self.Wo = np.zeros(self.D)
        self.G = np.full((T, self.D), old_init)
        self.frozen = np.zeros(self.D, bool)       # per column
        self.frozen_rows = np.zeros(T, bool)
        self.n_tasks = 0
        self.born = []
        self.next_id = 0
        self.reset_adam()

    def params(self):
        return (N_IN + 1) * self.H + (self.D + self.H) * (1 + self.n_tasks)

    def reset_adam(self):
        self.m, self.v, self.t = {}, {}, 0

    def trainable(self, k):
        free = int((~self.frozen).sum())
        hid_free = int((~self.frozen[self.D:]).sum())
        return hid_free * (N_IN + 1) + free + k * (self.D + self.H)

    def eff(self, cols):
        g = np.tanh(self.G[list(cols)])
        return g * (np.abs(g) > THR)

    def feats(self):
        h = np.tanh(XS @ self.Wi + self.bi)
        if self.D:
            return np.concatenate([XS, np.ones((NQ, 1)), h], 1)
        return h

    def logits(self, cols, F=None, E=None):
        F = self.feats() if F is None else F
        E = self.eff(cols) if E is None else E
        return F @ (E * self.Wo[None, :]).T

    def fwd_cost(self, E):
        union = int((E[:, self.D:] != 0).any(0).sum())
        return NQ * N_IN * union + NQ * 2 * int((E != 0).sum())

    def mem(self, k):
        self.led.mem(self.params() + 2 * self.trainable(k))

    def add_node(self, Y, batch, cands=8):
        if self.H >= self.cap:
            return False
        A = self.rng.normal(0, 0.8, (N_IN, cands))
        hh = np.tanh(XS @ A)
        R = sigmoid(self.logits(batch)) - Y[:, batch]
        sc = np.abs(hh.T @ R).sum(1) / (np.linalg.norm(hh, axis=0) + 1e-9)
        a = A[:, int(np.argmax(sc))]
        self.led.compute += NQ * N_IN * cands + NQ * (N_IN * self.H) + NQ * len(batch) * 2 * (self.H + self.D)
        self.Wi = np.concatenate([self.Wi, a[:, None]], 1)
        self.bi = np.append(self.bi, 0.0)
        self.Wo = np.append(self.Wo, 0.0)
        col = np.full((self.T, 1), self.old_init)
        for t in batch:
            col[t, 0] = self.on_init + self.rng.normal(0, 0.2)
        self.G = np.concatenate([self.G, col], 1)
        self.frozen = np.append(self.frozen, False)
        self.born.append(self.next_id)
        self.next_id += 1
        self.H += 1
        self.reset_adam()
        self.mem(len(batch))
        return True

    def remove_nodes(self, idx):
        keep = np.ones(self.H, bool)
        keep[list(idx)] = False
        kc = np.concatenate([np.ones(self.D, bool), keep])
        self.Wi, self.bi = self.Wi[:, keep], self.bi[keep]
        self.Wo, self.G, self.frozen = self.Wo[kc], self.G[:, kc], self.frozen[kc]
        self.born = [b for b, k in zip(self.born, keep) if k]
        self.H = int(keep.sum())
        self.reset_adam()

    def correct(self, Y, cols):
        cols = list(cols)
        E = self.eff(cols)
        self.led.compute += self.fwd_cost(E)
        z = self.logits(cols, E=E)
        return ((z > 0) == (Y[:, cols] > 0.5)).sum(0)

    def step(self, Y, cols, rows_free=None):
        cols = list(cols)
        F = self.feats()
        D = self.D
        g = np.tanh(self.G[cols])
        E = g * (np.abs(g) > THR)
        z = F @ (E * self.Wo[None, :]).T
        y = Y[:, cols]
        p = sigmoid(z)
        right = ((z > 0) == (y > 0.5)).sum(0)
        dz = (p - y) / NQ
        dWo = np.einsum("qk,kj,qj->j", dz, E, F)
        dGg = np.einsum("qk,qj,j->kj", dz, F, self.Wo)
        if self.lam:
            dGg = dGg + self.lam * np.sign(g) / max(1, self.H + D)
        dG = dGg * (1 - g ** 2)
        h = F[:, D:]
        dh = (dz @ E[:, D:]) * self.Wo[None, D:]
        dpre = dh * (1 - h ** 2)
        free = ~self.frozen
        grads = {"Wi": (XS.T @ dpre) * free[None, D:], "bi": dpre.sum(0) * free[D:], "Wo": dWo * free}
        rf = np.ones(len(cols), bool) if rows_free is None else np.array([rows_free[c] for c in cols])
        grads["G"] = dG * rf[:, None]
        self.t += 1
        t, lr, b1, b2, eps = self.t, self.lr, 0.9, 0.999, 1e-8
        for name, gr in grads.items():
            m = self.m.get(name)
            if m is None:
                m = np.zeros_like(self.G if name == "G" else gr)
                v = np.zeros_like(m)
            else:
                v = self.v[name]
            if name == "G":
                m[cols] = b1 * m[cols] + (1 - b1) * gr
                v[cols] = b2 * v[cols] + (1 - b2) * gr * gr
                d = lr * (m[cols] / (1 - b1 ** t)) / (np.sqrt(v[cols] / (1 - b2 ** t)) + eps)
                self.G[cols] -= d * rf[:, None]
            else:
                m = b1 * m + (1 - b1) * gr
                v = b2 * v + (1 - b2) * gr * gr
                d = lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
                if name == "Wi":
                    self.Wi -= d
                elif name == "bi":
                    self.bi -= d
                else:
                    self.Wo -= d
            self.m[name], self.v[name] = m, v
        fc = self.fwd_cost(E)
        union_free = int(((E[:, D:] != 0).any(0) & free[D:]).sum())
        self.led.compute += fc + 2 * (NQ * N_IN * union_free + NQ * 2 * int((E != 0).sum()))
        self.led.steps += 1
        self.mem(len(cols))
        return right

    def ablate(self, Y, cols):
        """ablation effect of switching off each HIDDEN node, per task; shape (H, k)."""
        cols = list(cols)
        F = self.feats()
        E = self.eff(cols)
        base = F @ (E * self.Wo[None, :]).T
        yb = Y[:, cols] > 0.5
        r0 = ((base > 0) == yb).sum(0)
        eff = np.zeros((self.H, len(cols)), int)
        for j in range(self.H):
            c = self.D + j
            z = base - np.outer(F[:, c], E[:, c] * self.Wo[c])
            eff[j] = r0 - ((z > 0) == yb).sum(0)
        self.led.compute += self.fwd_cost(E) + NQ * 2 * int((E != 0).sum())
        return eff


def stall_grow(net, Y, cols, hist, wrong, W):
    hist.append(wrong)
    if len(hist) > W and min(hist[-W:]) >= min(hist[:-W]) and wrong > 0:
        net.add_node(Y, cols)
        hist.clear()


def prune(net, Y, cols):
    """remove nodes, least ablation effect first, while no task in cols loses a right answer."""
    cols = list(cols)
    if not cols or net.H == 0:
        return
    base = net.correct(Y, cols)
    effs = net.ablate(Y, cols).sum(1)
    ids = [net.born[int(j)] for j in np.argsort(effs, kind="stable")]
    for bid in ids:
        j = net.born.index(bid)
        saved = (net.Wi.copy(), net.bi.copy(), net.Wo.copy(), net.G.copy(), list(net.born), net.frozen.copy(), net.H)
        net.remove_nodes([j])
        if (net.correct(Y, cols) < base).any():
            net.Wi, net.bi, net.Wo, net.G, net.born, net.frozen, net.H = saved
            net.reset_adam()


def drop_idle(net, upto):
    """remove nodes that are off for every task so far (free, no checking needed)."""
    on = (np.abs(np.tanh(net.G[:upto, net.D:])) > THR).any(0)
    dead = [j for j in range(net.H) if not on[j]]
    if dead:
        net.remove_nodes(dead)


FAILS = []


def phase(net, Y, new, arm, P, max_steps):
    """teach task `new`. arm: 'mixed' (new + k weakest old tasks per step), 'new_only' (new task alone)."""
    old = list(range(new))
    W = P.get("window", 50)
    te = P.get("test_every", 10)
    k = min(P.get("k", 2), len(old))
    mode = P.get("grow", "stall")
    S = P.get("fail_steps", 600)
    last_acc = {t: NQ for t in old}
    rows_free = P.get("rows_free")
    hist, since = [], 0
    for s in range(1, max_steps + 1):
        if arm == "mixed" and old:
            sel = sorted(old, key=lambda t: last_acc[t])[:k]
            batch = [new] + sel
        else:
            batch = [new]
        right = net.step(Y, batch, rows_free)
        for t, r in zip(batch[1:], right[1:]):
            last_acc[t] = int(r)
        if arm == "mixed" and old and s % te == 0:
            acc = net.correct(Y, old)
            last_acc.update({t: int(a) for t, a in zip(old, acc)})
        if right[0] == NQ and net.correct(Y, [new])[0] < NQ:
            right[0] = NQ - 1
        if right[0] == NQ:
            if arm != "mixed" or not old:
                return s
            acc = net.correct(Y, old)
            last_acc.update({t: int(a) for t, a in zip(old, acc)})
            if all(last_acc[t] == NQ for t in old):
                return s
        wrong = sum(NQ - int(r) for r in right)
        if mode == "stall":
            stall_grow(net, Y, batch, hist, wrong, W)
        else:                                        # grow only after a whole stretch of lessons failed
            since += 1
            if since >= S:
                net.add_node(Y, batch)
                since = 0
    FAILS.append(("phase", arm, new))
    return None


def joint_phase(net, Y, cols, P, max_steps):
    cols = list(cols)
    hist = []
    W = P.get("window", 50)
    for s in range(1, max_steps + 1):
        right = net.step(Y, cols)
        if (right == NQ).all() and (net.correct(Y, cols) == NQ).all():
            return s
        stall_grow(net, Y, cols, hist, int((NQ - right).sum()), W)
    FAILS.append(("joint", len(cols)))
    return None


def freeze_after(net, Y, new, freeze_gate=True, freeze_nodes=True):
    """switch off, in this task's gate row, nodes it does not need (least ablation effect first, each cut kept
    only if the task stays learned); then freeze every node it still uses and its gate row."""
    eff = net.ablate(Y, [new])[:, 0]
    for j in [int(j) for j in np.argsort(eff, kind="stable")]:
        c = net.D + j
        if abs(np.tanh(net.G[new, c])) <= THR:
            continue
        old = net.G[new, c]
        net.G[new, c] = 0.0
        if net.correct(Y, [new])[0] < NQ:
            net.G[new, c] = old
    used = np.abs(np.tanh(net.G[new])) > THR
    if freeze_nodes:
        net.frozen |= used
    if freeze_gate:
        net.frozen_rows[new] = True
    drop = [j for j in range(net.H) if freeze_nodes and not net.frozen[net.D + j]
            and not (np.abs(np.tanh(net.G[:new + 1, net.D + j])) > THR).any()]
    if drop:
        net.remove_nodes(drop)
    net.reset_adam()


def tasks_for(family, n, seed):
    trng = np.random.default_rng([seed, 1, n, 0 if family == "random" else 1])
    return make_tasks(family, n, trng).T.copy()


def run(arm, family, n, seed, P=None, cap=10 ** 9, max_steps=3000):
    """arms: shared_mixed | gate_frozen (old gate rows fixed, weights open, mixed lessons) | freeze_used | together | shared_nomix (open, new task alone)."""
    global THR
    P = dict(P or {})
    THR = P.get("thr", 0.5)
    FAILS.clear()
    Y = tasks_for(family, n, seed)
    rng = np.random.default_rng([seed, 3, n])
    led = Led()
    grew_tasks = 0
    net = SNet(rng, led, n, cap=cap, lr=P.get("lr", 0.05), lam=P.get("lam", 0.0), old_init=P.get("old_init", 0.0),
               direct=P.get("direct", False))
    if arm == "together":
        net.n_tasks = n
        if net.D:
            net.G[:, :net.D] = 1.0 + rng.normal(0, 0.2, (n, net.D))
        net.add_node(Y, list(range(n)))
        joint_phase(net, Y, range(n), P, max_steps * 4)
        prune(net, Y, range(n))
    else:
        for i in range(n):
            net.n_tasks = i + 1
            if net.D:
                net.G[i, :net.D] = 1.0 + rng.normal(0, 0.2, net.D)
            if net.H == 0:
                net.add_node(Y, [i])
            before = net.next_id
            if arm == "shared_mixed":
                phase(net, Y, i, "mixed", P, max_steps)
            elif arm == "shared_nomix":
                phase(net, Y, i, "new_only", P, max_steps)
            elif arm == "gate_frozen":
                P["rows_free"] = [not net.frozen_rows[t] for t in range(n)]
                phase(net, Y, i, "mixed", P, max_steps)
                net.frozen_rows[i] = True
            elif arm in ("cut_nomix", "cut_mixed"):
                # open weights; after each task, switch off in its gate row every node it does not need
                phase(net, Y, i, "new_only" if arm == "cut_nomix" else "mixed", P, max_steps)
                freeze_after(net, Y, i, freeze_gate=False, freeze_nodes=False)
            elif arm == "freeze_used":
                P["rows_free"] = [not net.frozen_rows[t] for t in range(n)]
                phase(net, Y, i, "new_only", P, max_steps)
                freeze_after(net, Y, i)
            else:
                raise ValueError(arm)
            if net.next_id > before:
                grew_tasks += 1
        if arm in ("shared_mixed", "shared_nomix", "gate_frozen", "cut_nomix", "cut_mixed"):
            drop_idle(net, n)
    right = net.correct(Y, range(n))
    on = (np.abs(np.tanh(net.G[:n])) > THR)
    return dict(arm=arm, family=family, n=n, seed=seed, kept=int((right == NQ).sum()),
                hidden=net.H, compute=led.compute, memory=led.peak_mem, steps=led.steps,
                params=net.params(), share_on=float(on[:, net.D:].mean()) if net.H else 0.0,
                nodes_per_task=float(on[:, net.D:].sum(1).mean()), grown=net.next_id, grew_tasks=grew_tasks, fails=len(FAILS),
                per_answer=float((on[:, net.D:].sum(1) * (N_IN + 2) + on[:, :net.D].sum(1) * 2).mean()), net=net, Y=Y)


# ---------------------------------------------------------------- controls from round four's code
def run_sep(arm, family, n, seed, cap=10 ** 9, P=None):
    """round four's separate-output arms, unchanged (ow.run), same tasks (ow builds them the same way)."""
    r = ow.run(arm, family, n, seed, P or {}, cap=cap)
    r["per_answer"] = float(r["hidden"] * (N_IN + 1) + N_IN + 1)   # every hidden node read, plus the output reads
    return r


def run_separate_networks(family, n, seed, max_steps=3000):
    """each task learned by its own small network (one output, grows when stalled, then pruned), summed."""
    Y = tasks_for(family, n, seed)
    tot_c = tot_m = 0.0
    hs, kept, per = [], 0, []
    for t in range(n):
        ow.FAILS.clear()
        rng = np.random.default_rng([seed, 4, n, t])
        led = ow.Ledger()
        net = ow.Net(rng, led, 1)
        net.add_output()
        net.add_node(Y[:, [t]], [0])
        ow.phase(net, Y[:, [t]], 0, "freeze", {}, max_steps)
        ow.prune(net, Y[:, [t]], [0])
        kept += int(net.correct(Y[:, [t]], [0])[0] == NQ)
        tot_c += led.compute
        tot_m += led.peak_mem
        hs.append(net.H)
        per.append(net.H * (N_IN + 1) + N_IN + 1)
    return dict(arm="separate_networks", family=family, n=n, seed=seed, kept=kept, hidden=float(np.mean(hs)),
                hidden_total=int(sum(hs)), compute=tot_c, memory=tot_m, per_answer=float(np.mean(per)))
