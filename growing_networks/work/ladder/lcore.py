"""ladder, round four: the round-three climb (r3_climb.py, copied and extended, not changed) with
  (1) honest work accounting split into parts (see `charge`),
  (2) ablation effect and attribution per task (see `reuse`),
  (3) an option `deep` that lets a new hidden node read earlier hidden nodes as well as the inputs.

Everything not listed above is the round-three rule, unchanged: squared-error loss (round three's; kept so the
numbers can be compared with t014 and named as the control loss), Adam, grow when the loss has not fallen 3 per cent
in 200 steps, nodes lined up by best of 24 random candidates, freeze every earlier node, the new task gets its own
answer nodes that read every hidden node.

Work measures (one pass = one question put to the network, for training; a training pass also does a backward pass):
  old    connections existing x questions (round three's definition; forward only).
  A      "new definition, everything computed": a connection costs one multiply-add per question only when its
         source node is not zero on that question; the network computes every task's answer nodes. Forward + backward
         (backward = 2 multiply-adds per trainable connection that is on the asked task's path).
  B      as A, but only the connections on the path to the asked task's own answer nodes are computed (the other
         tasks' answer nodes are switched off while this task is asked).
  C      as B, but earlier hidden nodes this task does not depend on (ablation effect 0) are also switched off.
Memory: stored numbers = connections + biases (one per alive hidden node and answer node).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tasks"))
from r3_climb import RUNGS, REPS, build_rung, layout  # noqa: E402

ADAM_B = (0.9, 0.999)
CAP = 1500
ACC_KEYS = ["old_ih", "old_hoS", "old_hoO", "f_ih", "f_hoS", "f_hoO", "b_ih", "b_hoS"]


class Net:
    def __init__(self, nin, rng, deep=False, topk=12, rate_small=0.01, rate_big=0.004):
        self.nin, self.rng, self.deep, self.topk = nin, rng, deep, topk
        self.H = 0
        self.O = 0
        self.Wih = np.zeros((nin, 0)); self.bh = np.zeros(0); self.Mih = np.zeros((nin, 0))
        self.Whh = np.zeros((0, 0)); self.Mhh = np.zeros((0, 0))
        self.Who = np.zeros((0, 0)); self.Mho = np.zeros((0, 0))
        self.Wio = np.zeros((nin, 0)); self.Mio = np.zeros((nin, 0)); self.bo = np.zeros(0)
        self.th = np.zeros(0, bool)
        self.to = np.zeros(0, bool)
        self.rung_of_hidden = []
        self.alive = np.zeros(0, bool)
        self.groups = []                 # (a, b) index ranges of hidden nodes; a group reads inputs and earlier groups
        self.heads = {}
        self.data = {}
        self.work = 0.0                  # old measure, whole network life
        self.rate_small, self.rate_big = rate_small, rate_big
        self.acc = None

    # ---- structure
    def n_conn(self):
        return int(self.Mih.sum() + self.Mho.sum() + self.Mio.sum() + self.Mhh.sum())

    def memory(self):
        return self.n_conn() + int(self.alive.sum()) + self.O

    def add_head(self, rung, X, Y, active):
        o = Y.shape[1]
        self.data[rung] = (X, Y, active)
        s = self.O
        self.heads[rung] = (s, s + o)
        self.O += o
        self.Who = np.hstack([self.Who, np.zeros((self.H, o))])
        mho = np.ones((self.H, o)); mho[~self.alive, :] = 0.0
        self.Mho = np.hstack([self.Mho, mho])
        self.Wio = np.hstack([self.Wio, self.rng.normal(0, 0.1, (self.nin, o)) * active[:, None]])
        self.Mio = np.hstack([self.Mio, np.repeat(active[:, None].astype(float), o, 1)])
        self.bo = np.concatenate([self.bo, np.zeros(o)])
        self.to = np.concatenate([self.to, np.ones(o, bool)])

    def attribution(self, rung):
        """A(v) = mean over questions of |a_v * d loss / d a_v| for every hidden node (squared-error loss on this
        task's answer nodes, gradient through every downstream node)."""
        X, Y, _ = self.data[rung]
        s, e = self.heads[rung]
        Hh, out = self.forward(X)
        d = (out[:, s:e] - Y) / len(X)
        dH = self.backward_H(Hh, d, s, e)
        return np.abs(Hh * dH).sum(0)           # = mean over questions given d carries 1/n

    def add_hidden(self, k, rung, resid):
        X, Y, active = self.data[rung]
        s, e = self.heads[rung]
        H0 = self.H
        src = None
        if self.deep and H0 > 0:
            att = self.attribution(rung)
            att[~self.alive] = -1
            n_src = min(self.topk, int(self.alive.sum())) if self.topk else int(self.alive.sum())
            src = np.argsort(-att)[:n_src]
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
        # append all k nodes as one group (they do not read each other)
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
        if self.deep:
            self.groups.append((H0, self.H))
        else:
            self.groups = [(0, self.H)]

    # ---- computation
    def forward(self, X, abl=None):
        H = self.H
        Hh = np.zeros((len(X), H))
        if H:
            Wi = self.Wih * self.Mih
            Wh = self.Whh * self.Mhh if self.Mhh.any() else None
            for a, b in self.groups:
                if (a, b) == (0, H):
                    pre = X @ Wi + self.bh
                else:
                    pre = X @ Wi[:, a:b] + self.bh[a:b]
                    if Wh is not None and a > 0:
                        pre = pre + Hh[:, :a] @ Wh[:a, a:b]
                act = np.tanh(pre)
                if abl is not None:
                    am = np.isin(np.arange(a, b), abl)
                    if am.any():
                        act[:, am] = 0.0
                Hh[:, a:b] = act
        out = Hh @ (self.Who * self.Mho) + X @ (self.Wio * self.Mio) + self.bo
        return Hh, out

    def backward_H(self, Hh, d, s, e, grads=None, X=None):
        """gradient of the loss with respect to every hidden node's output (through all later nodes).
        If grads is a dict, also fill gradients of Wih, bh, Whh."""
        H = self.H
        dH = d @ (self.Who * self.Mho)[:, s:e].T if H else np.zeros((len(d), 0))
        Wh = self.Whh * self.Mhh if (H and self.Mhh.any()) else None
        for a, b in reversed(self.groups):
            dpre = dH[:, a:b] * (1 - Hh[:, a:b] ** 2)
            if grads is not None:
                grads["Wih"][:, a:b] = (X.T @ dpre) * self.Mih[:, a:b]
                grads["bh"][a:b] = dpre.sum(0)
                if Wh is not None and a > 0:
                    grads["Whh"][:a, a:b] = (Hh[:, :a].T @ dpre) * self.Mhh[:a, a:b]
            if Wh is not None and a > 0:
                dH[:, :a] += dpre @ Wh[:a, a:b].T
            dH[:, a:b] = dH[:, a:b]          # unchanged: kept for attribution
        return dH

    def rung_acc(self, rung, abl=None):
        X, Y, _ = self.data[rung]
        s, e = self.heads[rung]
        _, out = self.forward(X, abl)
        return float(((out[:, s:e] > 0) == (Y > 0)).all(1).mean())

    def rung_ok(self, rung):
        X, Y, _ = self.data[rung]
        s, e = self.heads[rung]
        _, out = self.forward(X)
        return ((out[:, s:e] > 0) == (Y > 0)).all(1)

    # ---- work accounting
    def new_acc(self):
        self.acc = {k: np.zeros(CAP) for k in ACC_KEYS}
        self.acc.update(old_ioS=0.0, old_ioO=0.0, f_ioS=0.0, f_ioO=0.0, b_ioS=0.0, passes=0)

    def charge(self, X, Hh, rung, train=True):
        s, e = self.heads[rung]
        n = len(X)
        H = self.H
        nzx = (X != 0).sum(0).astype(float)
        nzh = (np.abs(Hh) > 1e-12).sum(0).astype(float)
        mS = self.Mho[:, s:e].sum(1); mO = self.Mho.sum(1) - mS
        ih_old = self.Mih.sum(0) + self.Mhh.sum(0)
        ih_nz = nzx @ self.Mih + nzh @ self.Mhh if H else np.zeros(0)
        a = self.acc
        a["old_ih"][:H] += n * ih_old; a["old_hoS"][:H] += n * mS; a["old_hoO"][:H] += n * mO
        ioS_m = self.Mio[:, s:e].sum(1); ioO_m = self.Mio.sum(1) - ioS_m
        a["old_ioS"] += n * ioS_m.sum(); a["old_ioO"] += n * ioO_m.sum()
        a["f_ih"][:H] += ih_nz; a["f_hoS"][:H] += nzh * mS; a["f_hoO"][:H] += nzh * mO
        a["f_ioS"] += float(nzx @ ioS_m); a["f_ioO"] += float(nzx @ ioO_m)
        if train:
            a["b_ih"][:H] += 2 * ih_nz * self.th
            a["b_hoS"][:H] += 2 * nzh * mS
            a["b_ioS"] += 2 * float(nzx @ ioS_m)
        a["passes"] += 1
        self.work += n * self.n_conn()

    def classes(self, rung, used):
        """split the accumulated work of `rung` into classes. used: bool array over hidden nodes (ablation effect > 0)."""
        a = self.acc
        H = self.H
        own = np.array([r == rung for r in self.rung_of_hidden], bool)
        earlier = ~own
        eu, en = earlier & used, earlier & ~used
        out = {}
        for m, ih, hoS, hoO, ioS, ioO in (("old", "old_ih", "old_hoS", "old_hoO", "old_ioS", "old_ioO"),
                                        ("new", "f_ih", "f_hoS", "f_hoO", "f_ioS", "f_ioO")):
            pa = a[ih][:H] + a[hoS][:H]
            c = dict(own=float(pa[own].sum()), head_inputs=float(a[ioS]), earlier_used=float(pa[eu].sum()),
                     earlier_unused=float(pa[en].sum()), other_heads=float(a[hoO][:H].sum() + a[ioO]))
            if m == "new":
                bw = a["b_ih"][:H] + a["b_hoS"][:H]
                c["own"] += float(bw[own].sum()); c["head_inputs"] += a["b_ioS"]
                c["earlier_used"] += float(bw[eu].sum()); c["earlier_unused"] += float(bw[en].sum())
            out[m] = c
        n = out["new"]
        A = sum(n.values())
        B = A - n["other_heads"]
        C = B - n["earlier_unused"]
        # frozen earlier nodes see the same questions every step, so their outputs could be kept after the first pass
        # (cached): their own input connections would then be paid once per task instead of once per step
        passes = max(1, a["passes"])
        sav = a["f_ih"][:H] * (passes - 1) / passes
        Bc = B - float(sav[earlier].sum())
        Cc = C - float(sav[eu].sum())
        return dict(split_old=out["old"], split_new=out["new"], old=sum(out["old"].values()), A=A, B=B, C=C, Bc=Bc, Cc=Cc)

    # ---- fit (freeze mode only: everything earlier is frozen, the new task's answer nodes and new nodes train)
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
        loss_win_start, win_start_step = None, 0
        while step < max_steps:
            Hh, out = self.forward(X)
            self.charge(X, Hh, rung)
            diff = out[:, s:e] - Y
            loss = 0.5 * float((diff ** 2).sum()) / n
            if ((out[:, s:e] > 0) == (Y > 0)).all():
                return dict(steps=step, mastered=True, new_nodes=n_new)
            d = diff / n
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
            if step - win_start_step >= window:
                if loss_win_start is not None and (loss_win_start - loss) < gain * loss_win_start:
                    if n_new < max_new:
                        k = min(chunk_cap, max(1, n_new // 2))
                        _, o2 = self.forward(X)
                        self.add_hidden(k, rung, o2[:, s:e] - Y)
                        n_new += k
                        reset_adam(); t_adam = 0
                loss_win_start, win_start_step = loss, step
            elif loss_win_start is None:
                loss_win_start, win_start_step = loss, step
        return dict(steps=step, mastered=False, new_nodes=n_new)

    # ---- reuse measurement for one task, on the network as it is
    def reuse(self, rung):
        s, e = self.heads[rung]
        own = np.array([r == rung for r in self.rung_of_hidden], bool)
        read = np.where(self.alive & (self.Mho[:, s:e].sum(1) > 0))[0]
        acc0 = self.rung_acc(rung)
        D = np.zeros(self.H)
        for h in read:
            D[h] = acc0 - self.rung_acc(rung, abl=[h])
        A = self.attribution(rung)
        earlier = np.where(~own & (self.Mho[:, s:e].sum(1) > 0))[0]
        dep_e = [h for h in earlier if D[h] > 1e-12]
        dep_o = [h for h in np.where(own)[0] if D[h] > 1e-12]
        k = len(dep_e)
        top = set(earlier[np.argsort(-A[earlier])[:k]].tolist()) if k else set()
        overlap = (len(top & set(dep_e)) / k) if k else None
        grp_earlier = self.rung_acc(rung, abl=list(earlier)) if len(earlier) else acc0
        grp_own = self.rung_acc(rung, abl=list(np.where(own)[0])) if own.any() else acc0
        # share of forward computation (nonzero-source multiply-adds, forward only, path to this task) on earlier nodes
        X = self.data[rung][0]
        Hh, _ = self.forward(X)
        nzx = (X != 0).sum(0).astype(float); nzh = (np.abs(Hh) > 1e-12).sum(0).astype(float)
        per_node = (nzx @ self.Mih + nzh @ self.Mhh) + nzh * self.Mho[:, s:e].sum(1)
        io = float(nzx @ self.Mio[:, s:e].sum(1))
        tot = float(per_node.sum()) + io
        dep_mask = np.zeros(self.H, bool); dep_mask[dep_e] = True
        return dict(hidden_then=int(self.alive.sum()), earlier_read=len(earlier), earlier_depended=len(dep_e),
                    own=int(own.sum()), own_depended=len(dep_o), acc=acc0, acc_without_all_earlier=grp_earlier,
                    acc_without_own=grp_own, attribution_overlap=overlap,
                    share_nodes_depended=(len(dep_e) / max(1, self.H_at(rung))),
                    share_compute_read=float(per_node[~own].sum() / tot) if tot else 0.0,
                    share_compute_depended=float(per_node[dep_mask].sum() / tot) if tot else 0.0,
                    D=D.tolist() if False else None), dep_mask

    def H_at(self, rung):
        """hidden nodes existing when `rung` was finished = nodes of this rung and every earlier one"""
        order = RUNGS_ORDER
        i = order.index(rung)
        return sum(1 for r in self.rung_of_hidden if r in order[:i + 1])

    def verify_cost_B(self, upto_rungs):
        """forward cost (path only, nonzero sources) of re-testing every rung in upto_rungs once"""
        tot = 0.0
        for r in upto_rungs:
            X = self.data[r][0]; s, e = self.heads[r]
            Hh, _ = self.forward(X)
            nzx = (X != 0).sum(0).astype(float); nzh = (np.abs(Hh) > 1e-12).sum(0).astype(float)
            tot += float((nzx @ self.Mih + nzh @ self.Mhh).sum() + (nzh * self.Mho[:, s:e].sum(1)).sum()
                         + nzx @ self.Mio[:, s:e].sum(1))
        return tot


RUNGS_ORDER = list(RUNGS)


def climb(rep, seed, rungs=RUNGS, deep=False, topk=12, max_steps=None):
    """Teach `rungs` in order to ONE network (everything earlier frozen). Returns net and one row per rung."""
    global RUNGS_ORDER
    RUNGS_ORDER = list(rungs)
    rng = np.random.default_rng(seed)
    pos, nin = layout(rep)
    net = Net(nin, rng, deep=deep, topk=topk)
    rows = []
    taught = []
    for r in rungs:
        X, Y, active = build_rung(r, rep)
        net.add_head(r, X, Y, active)
        net.th[:] = False; net.to[:] = False
        s, e = net.heads[r]
        net.to[s:e] = True
        w0 = net.work
        net.new_acc()
        big = len(X) > 100
        ms = max_steps or (40000 if big else 6000)
        rt = net.rate_big if big else net.rate_small
        H0 = net.H
        res = net.fit(r, ms, rt)
        info, dep_mask = net.reuse(r)
        cls = net.classes(r, dep_mask)
        kept = {q: float(net.rung_ok(q).mean()) for q in taught + [r]}
        row = dict(rung=r, mastered=res["mastered"], steps=res["steps"], new_nodes=net.H - H0, hidden=int(net.alive.sum()),
                   conn=net.n_conn(), memory=net.memory(), work_old=net.work - w0, n_q=len(X), reuse=info,
                   work=cls, verify_B=net.verify_cost_B(taught + [r]),
                   all_kept=bool(all(k == 1.0 for k in kept.values())))
        rows.append(row)
        taught.append(r)
    return net, rows
