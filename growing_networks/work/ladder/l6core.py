"""ladder, round five: the round-four climb (lcore.py, unchanged) extended with
  (1) cross-entropy loss (round four's default; lcore used squared error to match round three),
  (2) a short PILOT per new task with every earlier hidden node connected, after which the task's answer nodes
      and (separately) its new hidden nodes keep only the earlier nodes with the largest attribution
      (policy: 'all', an integer K, or 'mass' = fewest nodes carrying 90 per cent of the attribution),
  (3) work counted only on nodes that lie on a path to the asked task's answer nodes ("needed" nodes), so cut
      reads really save compute, plus a variant where frozen earlier nodes are computed once per task and kept
      (their outputs are then stored: `cache_numbers` counts that memory),
  (4) optional SHARED OUTPUTS (see shared.py).

Work measure used for every number here (P): one multiply-add per connection whose source is not zero, only for nodes
that lie on a path to the asked task's answer nodes, one question at a time, forward at every step; a training
step also pays a backward pass of 2 multiply-adds per TRAINABLE connection on that path (new hidden nodes' input
connections and the task's answer-node connections). The pilot's steps are counted. Re-testing earlier tasks is not
charged (frozen nodes, and earlier answer nodes never read later nodes, so they cannot change; checked at the end).
Pc: as P, but a frozen node's own input connections are paid once per task instead of once per step.
Memory: stored numbers = connections that exist + one bias per hidden node and answer node.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lcore  # noqa: E402
from lcore import RUNGS, ADAM_B, layout, build_rung  # noqa: E402


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def select(att, policy):
    """att: attributions of the earlier nodes (1-d). Returns indices (into att) to keep."""
    n = len(att)
    if policy == "all" or n == 0:
        return np.arange(n)
    order = np.argsort(-att)
    if policy == "mass":
        tot = att.sum()
        if tot <= 0:
            return np.arange(n)
        c = np.cumsum(att[order]) / tot
        k = int(np.searchsorted(c, 0.9) + 1)
        return order[:max(k, 2)]
    return order[:min(int(policy), n)]


class Net6(lcore.Net):
    def __init__(self, nin, rng, loss="ce", head_policy="all", hid_policy="all", pilot=300, **kw):
        super().__init__(nin, rng, deep=True, **kw)
        self.loss, self.head_policy, self.hid_policy, self.pilot = loss, head_policy, hid_policy, pilot
        self.sel_hid = {}
        self.own_src = True              # may a new node read the task's own earlier new nodes (chunks)?
        self._need = None
        self.fw = None

    # -- loss pieces
    def dloss(self, out, Y):
        """gradient of the loss with respect to the outputs, summed over questions (divide by n outside)"""
        if self.loss == "ce":
            return -Y * sig(-Y * out)
        return out - Y

    def loss_value(self, out, Y):
        if self.loss == "ce":
            return float(np.logaddexp(0, -Y * out).sum()) / len(Y)
        return 0.5 * float(((out - Y) ** 2).sum()) / len(Y)

    def attribution(self, rung):
        X, Y, _ = self.data[rung]
        s, e = self.heads[rung]
        Hh, out = self.forward(X)
        d = self.dloss(out[:, s:e], Y) / len(X)
        dH = self.backward_H(Hh, d, s, e)
        return np.abs(Hh * dH).sum(0)

    # -- structure
    def add_hidden(self, k, rung, resid):
        X, Y, active = self.data[rung]
        s, e = self.heads[rung]
        H0 = self.H
        own = np.array([r == rung for r in self.rung_of_hidden], bool)
        src = None
        if H0 > 0 and self.hid_policy != "none":
            if self.hid_policy == "all" or rung not in self.sel_hid:
                src = np.where(self.alive)[0]
            else:
                src = np.union1d(self.sel_hid[rung], np.where(own & self.alive)[0] if self.own_src else []).astype(int)
                if len(src) == 0:
                    src = None
        newW = []
        Hh0 = self.forward(X)[0] if src is not None else None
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
        self.alive = np.concatenate([self.alive, np.ones(k, bool)])
        self.Whh = np.pad(self.Whh, ((0, k), (0, k))); self.Mhh = np.pad(self.Mhh, ((0, k), (0, k)))
        if src is not None:
            for j, (_, _, wh) in enumerate(newW):
                self.Whh[src, H0 + j] = wh
                self.Mhh[src, H0 + j] = 1.0
        self.Who = np.vstack([self.Who, np.zeros((k, self.O))])
        m = np.zeros((k, self.O)); m[:, s:] = 1.0
        self.Mho = np.vstack([self.Mho, m])
        self.H += k
        self.groups.append((H0, self.H))
        self._need = None

    # -- which nodes lie on a path to the asked task's answer nodes
    def need_mask(self, rung):
        if self._need is None:
            s, e = self.heads[rung]
            need = (self.Mho[:, s:e].sum(1) > 0) & self.alive
            for a, b in reversed(self.groups):
                sub = need[a:b]
                if sub.any():
                    need = need | (self.Mhh[:, a:b][:, sub].sum(1) > 0)
            self._need = need
        return self._need

    def charge6(self, X, Hh, rung):
        s, e = self.heads[rung]
        n = len(X)
        H = self.H
        need = self.need_mask(rung)
        nzx = (X != 0).sum(0).astype(float)
        nzh = (np.abs(Hh) > 1e-12).sum(0).astype(float)
        ih_nz = (nzx @ self.Mih + nzh @ self.Mhh) * need if H else np.zeros(0)
        mS = self.Mho[:, s:e].sum(1)
        ioS = float(nzx @ self.Mio[:, s:e].sum(1))
        a = self.acc
        a["fw"][:H] += ih_nz
        a["ho"] += float((nzh * mS).sum()) + ioS                   # head reads: paid every step
        a["bw"] += 2 * float((ih_nz * self.th).sum()) + 2 * float((nzh * mS).sum()) + 2 * ioS
        a["passes"] += 1
        self.work += n * self.n_conn()

    def new_acc6(self):
        self.acc = dict(fw=np.zeros(lcore.CAP), ho=0.0, bw=0.0, passes=0)

    def finish_cost(self, rung):
        a = self.acc
        H = self.H
        own = np.array([r == rung for r in self.rung_of_hidden], bool)
        need = self.need_mask(rung)
        passes = max(1, a["passes"])
        fw = a["fw"][:H]
        P = float(fw.sum() + a["ho"] + a["bw"])
        frozen = need & ~own
        Pc = P - float((fw[frozen] * (passes - 1) / passes).sum())
        return P, Pc, int(frozen.sum())

    # -- fit
    def fit(self, rung, max_steps, rate, window=200, gain=0.03, chunk_cap=64, max_new=200):
        X, Y = self.data[rung][:2]
        s, e = self.heads[rung]
        n = len(X)
        n_new = 0
        step = 0
        names = ["Wih", "bh", "Who", "Wio", "bo", "Whh"]
        m = {}; v = {}

        def reset_adam():
            for nm in names:
                m[nm] = np.zeros_like(getattr(self, nm)); v[nm] = np.zeros_like(getattr(self, nm))
        reset_adam()
        t_adam = 0
        earlier = np.where(self.alive)[0]               # nodes that exist before this task: the only candidates
        use_pilot = len(earlier) > 0 and (self.head_policy != "all" or self.hid_policy not in ("all", "none"))
        pilot_end = self.pilot if use_pilot else 0
        info = dict(pilot_steps=0, head_reads=len(earlier), hid_src=len(earlier), n_earlier=len(earlier))
        loss_win_start, win_start_step = None, 0
        while step < max_steps:
            Hh, out = self.forward(X)
            self.charge6(X, Hh, rung)
            loss = self.loss_value(out[:, s:e], Y)
            if ((out[:, s:e] > 0) == (Y > 0)).all():
                return dict(steps=step, mastered=True, new_nodes=n_new, **info)
            if use_pilot and step == pilot_end:
                att = self.attribution(rung)[earlier]
                kh = earlier[select(att, self.head_policy)]
                ks = earlier[select(att, self.hid_policy)] if self.hid_policy not in ("none",) else np.array([], int)
                drop = np.setdiff1d(earlier, kh)
                self.Who[drop, s:e] = 0.0; self.Mho[drop, s:e] = 0.0
                self.sel_hid[rung] = ks
                self._need = None
                info.update(pilot_steps=step, head_reads=len(kh), hid_src=len(ks))
                use_pilot = False
                reset_adam(); t_adam = 0
                loss_win_start, win_start_step = None, step
                continue
            d = self.dloss(out[:, s:e], Y) / n
            g = {nm: np.zeros_like(getattr(self, nm)) for nm in names}
            g["Wio"][:, s:e] = (X.T @ d) * self.Mio[:, s:e]
            g["bo"][s:e] = d.sum(0)
            if self.H:
                g["Who"][:, s:e] = (Hh.T @ d) * self.Mho[:, s:e]
                self.backward_H(Hh, d, s, e, grads=g, X=X)
            g["Wih"] *= self.th[None, :]; g["bh"] *= self.th; g["Whh"] *= self.th[None, :]
            t_adam += 1
            for nm in names:
                if getattr(self, nm).size == 0:
                    continue
                m[nm] = ADAM_B[0] * m[nm] + (1 - ADAM_B[0]) * g[nm]
                v[nm] = ADAM_B[1] * v[nm] + (1 - ADAM_B[1]) * g[nm] ** 2
                upd = rate * (m[nm] / (1 - ADAM_B[0] ** t_adam)) / (np.sqrt(v[nm] / (1 - ADAM_B[1] ** t_adam)) + 1e-8)
                setattr(self, nm, getattr(self, nm) - upd)
            step += 1
            if use_pilot:
                continue
            if step - win_start_step >= window:
                if loss_win_start is not None and (loss_win_start - loss) < gain * loss_win_start:
                    if n_new < max_new:
                        k = min(chunk_cap, max(1, n_new // 2))
                        _, o2 = self.forward(X)
                        self.add_hidden(k, rung, self.dloss(o2[:, s:e], Y))
                        n_new += k
                        reset_adam(); t_adam = 0
                loss_win_start, win_start_step = loss, step
            elif loss_win_start is None:
                loss_win_start, win_start_step = loss, step
        return dict(steps=step, mastered=False, new_nodes=n_new, **info)


def climb(rep, seed, rungs=RUNGS, loss="ce", head_policy="all", hid_policy="all", pilot=300, max_steps=None, own_src=True):
    lcore.RUNGS_ORDER = list(rungs)
    rng = np.random.default_rng(seed)
    pos, nin = layout(rep)
    net = Net6(nin, rng, loss=loss, head_policy=head_policy, hid_policy=hid_policy, pilot=pilot)
    net.own_src = own_src
    rows = []
    for r in rungs:
        X, Y, active = build_rung(r, rep)
        net.add_head(r, X, Y, active)
        net.th[:] = False; net.to[:] = False
        s, e = net.heads[r]
        net.to[s:e] = True
        net.new_acc6()
        net._need = None
        big = len(X) > 100
        ms = 40000 if big else (max_steps or 6000)
        rt = net.rate_big if big else net.rate_small
        H0 = net.H
        res = net.fit(r, ms, rt)
        P, Pc, nfrozen = net.finish_cost(r)
        rows.append(dict(rung=r, n_q=len(X), hidden=net.H, conn=net.n_conn(), memory=net.memory(), P=P, Pc=Pc,
                         cache_numbers=nfrozen * len(X), **res))
    kept = all(float(net.rung_ok(q).mean()) == 1.0 for q in rungs)
    for rr in rows:
        rr["all_kept_at_end"] = bool(kept)
    return net, rows
