"""ladder, round five, step 5: the ladder on ONE shared yes/no output node and ONE shared number output (14 nodes,
values -4..9), the task named by a signed gate (round-four experiment s001), instead of answer nodes per task.

How a task is named. Each task has its own learned row of numbers `gate_h` (one per hidden node) and `gate_i` (one per
input node); a hidden node's contribution to the shared output is its activation x tanh(gate) x its output weight, so a
task can switch a node off (gate near 0), keep it, or FLIP it (negative gate). The "instruction" here is a free label:
the task's identity selects its gate row; the ladder's tasks are not built from shared parts, so a structured
instruction does not apply. Each task also has its own output offset (one number per output node it uses).

What is frozen. A hidden node's input weights are frozen when its task is mastered (as in the climb). The weight from
a hidden node (or an input) to a kind of output (yes/no or number) is created by the first task of that kind that
reads it and frozen when that task is mastered; later tasks of that kind can only gate it. A task may add new hidden
nodes; their output weights are theirs to train, and other tasks have gate 0 on them, so old tasks cannot change.
Reading earlier nodes: after a pilot (see l6core) the task keeps the earlier nodes with the largest attribution
(policy `all`, an integer K, or `mass`), for its output and, separately, for its new hidden nodes.
Work: as in l6core (P): multiply-adds on nodes that lie on a path to the output asked, + 1 multiplication per gated
read, + 2x for trainable connections and gates in a training step.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lcore  # noqa: E402
from lcore import RUNGS, ADAM_B, layout, build_rung  # noqa: E402
from l6core import sig, select  # noqa: E402

NUM_LO, NUM_N = -4, 14
BOOL_TASKS = {"copy", "not", "and", "or", "same", "different", "expr3", "equal", "less", "one_more"}
NCOL = 1 + NUM_N


def kind_of(rung):
    return "bool" if rung in BOOL_TASKS else "num"


def cols_of(kind):
    return np.array([0]) if kind == "bool" else np.arange(1, NCOL)


def pad_targets(rung, Y):
    """number tasks: map the task's own answer nodes (range lo..hi) onto the shared 14 value nodes"""
    if kind_of(rung) == "bool":
        return Y
    lo, hi = lcore.ANS_RANGE[rung] if hasattr(lcore, "ANS_RANGE") else __import__("r3_climb").ANS_RANGE[rung]
    Z = -np.ones((len(Y), NUM_N))
    Z[:, lo - NUM_LO: hi - NUM_LO + 1] = Y
    return Z


class SharedNet:
    def __init__(self, nin, rng, head_policy="all", hid_policy="all", pilot=300):
        self.nin, self.rng = nin, rng
        self.head_policy, self.hid_policy, self.pilot = head_policy, hid_policy, pilot
        self.H = 0
        self.Wih = np.zeros((nin, 0)); self.Mih = np.zeros((nin, 0)); self.bh = np.zeros(0)
        self.Whh = np.zeros((0, 0)); self.Mhh = np.zeros((0, 0))
        self.Who = np.zeros((0, NCOL)); self.Mho = np.zeros((0, NCOL))
        self.Wio = np.zeros((nin, NCOL)); self.Mio = np.zeros((nin, NCOL))
        self.th = np.zeros(0, bool)
        self.rung_of_hidden = []
        self.groups = []
        self.gate_h, self.gate_i, self.bias, self.on_h, self.on_i = {}, {}, {}, {}, {}
        self.data = {}
        self.sel_hid = {}
        self.used_h = {"bool": np.zeros(0, bool), "num": np.zeros(0, bool)}
        self.used_i = {"bool": np.zeros(nin, bool), "num": np.zeros(nin, bool)}
        self.n_bias = 0
        self._need = None
        self.acc = None

    # ------------------------------------------------ sizes
    def n_conn(self):
        return int(self.Mih.sum() + self.Mhh.sum() + self.Mho.sum() + self.Mio.sum())

    def memory(self):
        gates = sum(int(self.on_h[r].sum() + self.on_i[r].sum()) for r in self.gate_h)
        return self.n_conn() + self.H + self.n_bias + gates

    # ------------------------------------------------ hidden structure
    def hidden_forward(self, X):
        H = self.H
        Hh = np.zeros((len(X), H))
        if H:
            Wi = self.Wih * self.Mih
            Wh = self.Whh * self.Mhh
            for a, b in self.groups:
                pre = X @ Wi[:, a:b] + self.bh[a:b]
                if a > 0:
                    pre = pre + Hh[:, :a] @ Wh[:a, a:b]
                Hh[:, a:b] = np.tanh(pre)
        return Hh

    def backward_from_dH(self, Hh, dH, grads, X):
        Wh = self.Whh * self.Mhh
        dH = dH.copy()
        for a, b in reversed(self.groups):
            dpre = dH[:, a:b] * (1 - Hh[:, a:b] ** 2)
            grads["Wih"][:, a:b] = (X.T @ dpre) * self.Mih[:, a:b]
            grads["bh"][a:b] = dpre.sum(0)
            if a > 0:
                grads["Whh"][:a, a:b] = (Hh[:, :a].T @ dpre) * self.Mhh[:a, a:b]
                dH[:, :a] += dpre @ Wh[:a, a:b].T
        return dH

    def task_forward(self, rung, X, Hh=None):
        cols = cols_of(kind_of(rung))
        if Hh is None:
            Hh = self.hidden_forward(X)
        gh = np.tanh(self.gate_h[rung]) * self.on_h[rung]
        gi = np.tanh(self.gate_i[rung]) * self.on_i[rung]
        Wc = (self.Who * self.Mho)[:, cols]
        Wi = (self.Wio * self.Mio)[:, cols]
        out = (Hh * gh) @ Wc + (X * gi) @ Wi + self.bias[rung]
        return Hh, out, gh, gi, Wc, Wi

    def dloss(self, out, Y):
        return -Y * sig(-Y * out)

    def rung_ok(self, rung):
        X, Y = self.data[rung][:2]
        _, out = self.task_forward(rung, X)[:2]
        return ((out > 0) == (Y > 0)).all(1)

    def attribution(self, rung):
        X, Y = self.data[rung][:2]
        Hh, out, gh, gi, Wc, Wi = self.task_forward(rung, X)
        d = self.dloss(out, Y) / len(X)
        dH = (d @ Wc.T) * gh
        g = dict(Wih=np.zeros_like(self.Wih), bh=np.zeros_like(self.bh), Whh=np.zeros_like(self.Whh))
        dH = self.backward_from_dH(Hh, dH, g, X)
        return np.abs(Hh * dH).sum(0)

    # ------------------------------------------------ growth
    def add_hidden(self, k, rung, resid):
        X, Y, active = self.data[rung]
        kind = kind_of(rung)
        cols = cols_of(kind)
        H0 = self.H
        own = np.array([r == rung for r in self.rung_of_hidden], bool)
        src = None
        if H0 > 0 and self.hid_policy != "none":
            if self.hid_policy == "all" or rung not in self.sel_hid:
                src = np.arange(H0)
            else:
                src = np.union1d(self.sel_hid[rung], np.where(own)[0]).astype(int)
        Hh0 = self.hidden_forward(X) if src is not None else None
        newW = []
        for _ in range(k):
            best, bestc = None, -1
            for _c in range(24):
                w = self.rng.normal(0, 0.7, self.nin) * active
                b = float(self.rng.normal(0, 0.3))
                z = X @ w + b
                wh = None
                if src is not None:
                    wh = self.rng.normal(0, 0.5 / np.sqrt(max(1, len(src))), len(src))
                    z = z + Hh0[:, src] @ wh
                h = np.tanh(z)
                hc = h - h.mean()
                c = np.sqrt((((hc[:, None] * (resid - resid.mean(0))).sum(0)) ** 2).sum()) / (np.linalg.norm(hc) + 1e-9)
                if c > bestc:
                    bestc, best = c, (w, b, wh)
            newW.append(best)
        self.Wih = np.hstack([self.Wih, np.stack([w for w, _, _ in newW], 1)])
        self.Mih = np.hstack([self.Mih, np.repeat(active[:, None].astype(float), k, 1)])
        self.bh = np.concatenate([self.bh, [b for _, b, _ in newW]])
        self.th = np.concatenate([self.th, np.ones(k, bool)])
        self.rung_of_hidden += [rung] * k
        self.Whh = np.pad(self.Whh, ((0, k), (0, k))); self.Mhh = np.pad(self.Mhh, ((0, k), (0, k)))
        if src is not None:
            for j, (_, _, wh) in enumerate(newW):
                self.Whh[src, H0 + j] = wh
                self.Mhh[src, H0 + j] = 1.0
        self.Who = np.vstack([self.Who, np.zeros((k, NCOL))])
        m = np.zeros((k, NCOL)); m[:, cols] = 1.0
        self.Mho = np.vstack([self.Mho, m])
        for kd in ("bool", "num"):
            self.used_h[kd] = np.concatenate([self.used_h[kd], np.zeros(k, bool)])
        # every task's gate row grows: zero and off for tasks other than this one; on (gate 1) for this task
        for r in self.gate_h:
            ext = np.zeros(k)
            on = np.zeros(k)
            if r == rung:
                ext += 1.0; on += 1.0
            self.gate_h[r] = np.concatenate([self.gate_h[r], ext])
            self.on_h[r] = np.concatenate([self.on_h[r], on])
        self.H += k
        self.groups.append((H0, self.H))
        self._need = None

    # ------------------------------------------------ accounting
    def need_mask(self, rung):
        if self._need is None:
            need = self.on_h[rung] > 0
            for a, b in reversed(self.groups):
                sub = need[a:b]
                if sub.any():
                    need = need | (self.Mhh[:, a:b][:, sub].sum(1) > 0)
            self._need = need
        return self._need

    def charge(self, rung, X, Hh):
        H = self.H
        cols = cols_of(kind_of(rung))
        need = self.need_mask(rung)
        nzx = (X != 0).sum(0).astype(float)
        nzh = (np.abs(Hh) > 1e-12).sum(0).astype(float)
        ih_nz = (nzx @ self.Mih + nzh @ self.Mhh) * need if H else np.zeros(0)
        onh = self.on_h[rung] > 0
        readw = (self.Mho[:, cols].sum(1) * onh)               # output weights read from each node
        ho = float((nzh * readw).sum() + (nzh * onh).sum())      # + one gate multiplication per read node
        oni = self.on_i[rung] > 0
        io = float(nzx @ (self.Mio[:, cols].sum(1) * oni) + (nzx * oni).sum())
        a = self.acc
        a["fw"][:H] += ih_nz
        a["ho"] += ho + io
        trainrow = (~self.used_h[kind_of(rung)])
        a["bw"] += 2 * float((ih_nz * self.th).sum()) + 2 * float((nzh * readw * trainrow).sum()) \
            + 2 * float((nzh * onh).sum()) + 2 * io
        a["passes"] += 1

    def new_acc(self):
        self.acc = dict(fw=np.zeros(lcore.CAP), ho=0.0, bw=0.0, passes=0)

    def finish_cost(self, rung):
        a = self.acc
        H = self.H
        own = np.array([r == rung for r in self.rung_of_hidden], bool)
        need = self.need_mask(rung)
        passes = max(1, a["passes"])
        fw = a["fw"][:H]
        P = float(fw.sum() + a["ho"] + a["bw"])
        Pc = P - float((fw[need & ~own] * (passes - 1) / passes).sum())
        return P, Pc, int((need & ~own).sum())

    # ------------------------------------------------ teach one task
    def start_task(self, rung, X, Y, active):
        kind = kind_of(rung)
        cols = cols_of(kind)
        Yp = pad_targets(rung, Y)
        self.data[rung] = (X, Yp, active)
        self.gate_h[rung] = np.where(self.th | True, 0.5, 0.0) * np.ones(self.H)
        self.on_h[rung] = np.ones(self.H)
        self.gate_i[rung] = np.where(active, 1.0, 0.0)
        self.on_i[rung] = active.astype(float)
        self.bias[rung] = np.zeros(len(cols))
        self.n_bias += len(cols)
        # output weights: new connections for nodes/inputs no earlier task of this kind used
        newh = ~self.used_h[kind]
        self.Mho[np.ix_(np.where(newh)[0], cols)] = 1.0
        newi = active & ~self.used_i[kind]
        self.Mio[np.ix_(np.where(newi)[0], cols)] = 1.0
        self.Wio[np.ix_(np.where(newi)[0], cols)] = self.rng.normal(0, 0.1, (int(newi.sum()), len(cols)))
        self.th[:] = False
        self._need = None

    def finish_task(self, rung):
        kind = kind_of(rung)
        cols = cols_of(kind)
        self.used_h[kind] = (self.Mho[:, cols].sum(1) > 0) if self.H else np.zeros(0, bool)
        self.used_i[kind] = self.used_i[kind] | (self.Mio[:, cols].sum(1) > 0)

    def fit(self, rung, max_steps, rate, window=200, gain=0.03, chunk_cap=64, max_new=200):
        X, Y, active = self.data[rung]
        kind = kind_of(rung)
        cols = cols_of(kind)
        n = len(X)
        n_new = 0
        step = 0
        names = ["Wih", "bh", "Who", "Wio", "Whh", "gate_h", "gate_i", "bias"]
        m = {}; v = {}

        def cur(nm):
            return {"gate_h": self.gate_h[rung], "gate_i": self.gate_i[rung], "bias": self.bias[rung]}.get(nm) \
                if nm in ("gate_h", "gate_i", "bias") else getattr(self, nm)

        def put(nm, val):
            if nm == "gate_h": self.gate_h[rung] = val
            elif nm == "gate_i": self.gate_i[rung] = val
            elif nm == "bias": self.bias[rung] = val
            else: setattr(self, nm, val)

        def reset_adam():
            for nm in names:
                m[nm] = np.zeros_like(cur(nm)); v[nm] = np.zeros_like(cur(nm))
        reset_adam()
        t_adam = 0
        earlier = np.arange(self.H)
        use_pilot = len(earlier) > 0 and (self.head_policy != "all" or self.hid_policy not in ("all", "none"))
        pilot_end = self.pilot if use_pilot else 0
        info = dict(pilot_steps=0, head_reads=len(earlier), hid_src=len(earlier), n_earlier=len(earlier))
        loss_win_start, win_start_step = None, 0
        while step < max_steps:
            Hh, out, gh, gi, Wc, Wi = self.task_forward(rung, X)
            self.charge(rung, X, Hh)
            loss = float(np.logaddexp(0, -Y * out).sum()) / n
            if ((out > 0) == (Y > 0)).all():
                self.finish_task(rung)
                return dict(steps=step, mastered=True, new_nodes=n_new, **info)
            if use_pilot and step == pilot_end:
                att = self.attribution(rung)[earlier]
                kh = earlier[select(att, self.head_policy)]
                ks = earlier[select(att, self.hid_policy)] if self.hid_policy != "none" else np.array([], int)
                drop = np.setdiff1d(earlier, kh)
                self.on_h[rung][drop] = 0.0
                self.gate_h[rung][drop] = 0.0
                fresh = drop[~self.used_h[kind][drop]]
                self.Mho[np.ix_(fresh, cols)] = 0.0; self.Who[np.ix_(fresh, cols)] = 0.0
                self.sel_hid[rung] = ks
                self._need = None
                info.update(pilot_steps=step, head_reads=len(kh), hid_src=len(ks))
                use_pilot = False
                reset_adam(); t_adam = 0
                loss_win_start, win_start_step = None, step
                continue
            d = self.dloss(out, Y) / n
            dW = d @ Wc.T                                           # n x H : gradient on each node's gated output
            g = {nm: np.zeros_like(cur(nm)) for nm in names}
            trow = (~self.used_h[kind]).astype(float)[:, None]
            g["Who"][:, cols] = ((Hh * gh).T @ d) * self.Mho[:, cols] * trow
            tin = (~self.used_i[kind]).astype(float)[:, None]
            g["Wio"][:, cols] = ((X * gi).T @ d) * self.Mio[:, cols] * tin
            g["gate_h"] = (Hh * dW).sum(0) * (1 - np.tanh(self.gate_h[rung]) ** 2) * self.on_h[rung]
            g["gate_i"] = (X * (d @ Wi.T)).sum(0) * (1 - np.tanh(self.gate_i[rung]) ** 2) * self.on_i[rung]
            g["bias"] = d.sum(0)
            if self.H:
                gg = dict(Wih=g["Wih"], bh=g["bh"], Whh=g["Whh"])
                self.backward_from_dH(Hh, dW * gh, gg, X)
            g["Wih"] *= self.th[None, :]; g["bh"] *= self.th; g["Whh"] *= self.th[None, :]
            t_adam += 1
            for nm in names:
                val = cur(nm)
                if val.size == 0:
                    continue
                m[nm] = ADAM_B[0] * m[nm] + (1 - ADAM_B[0]) * g[nm]
                v[nm] = ADAM_B[1] * v[nm] + (1 - ADAM_B[1]) * g[nm] ** 2
                upd = rate * (m[nm] / (1 - ADAM_B[0] ** t_adam)) / (np.sqrt(v[nm] / (1 - ADAM_B[1] ** t_adam)) + 1e-8)
                put(nm, val - upd)
            step += 1
            if use_pilot:
                continue
            if step - win_start_step >= window:
                if loss_win_start is not None and (loss_win_start - loss) < gain * loss_win_start:
                    if n_new < max_new:
                        k = min(chunk_cap, max(1, n_new // 2))
                        self.add_hidden(k, rung, self.dloss(self.task_forward(rung, X)[1], Y))
                        n_new += k
                        # the shapes of the trained arrays changed
                        reset_adam(); t_adam = 0
                loss_win_start, win_start_step = loss, step
            elif loss_win_start is None:
                loss_win_start, win_start_step = loss, step
        self.finish_task(rung)
        return dict(steps=step, mastered=False, new_nodes=n_new, **info)


def climb(rep, seed, rungs=RUNGS, head_policy="all", hid_policy="all", pilot=300, max_steps=None):
    rng = np.random.default_rng(seed)
    pos, nin = layout(rep)
    net = SharedNet(nin, rng, head_policy=head_policy, hid_policy=hid_policy, pilot=pilot)
    rows = []
    for r in rungs:
        X, Y, active = build_rung(r, rep)
        net.start_task(r, X, Y, active)
        net.new_acc()
        big = len(X) > 100
        ms = 40000 if big else (max_steps or 20000)
        rt = 0.004 if big else 0.01
        res = net.fit(r, ms, rt)
        P, Pc, nfrozen = net.finish_cost(r)
        rows.append(dict(rung=r, n_q=len(X), hidden=net.H, conn=net.n_conn(), memory=net.memory(), P=P, Pc=Pc,
                         cache_numbers=nfrozen * len(X), **res))
    kept = all(float(net.rung_ok(q).mean()) == 1.0 for q in rungs)
    for rr in rows:
        rr["all_kept_at_end"] = bool(kept)
    return net, rows
