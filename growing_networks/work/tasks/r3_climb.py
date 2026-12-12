"""Round three, `tasks`: ONE network up the whole ladder, under three ways of showing numbers.

Ladder (16 rungs, each with its own answer nodes; every question and answer is listed by build_rung):
  copy, not, and, or, same, different        one or two yes/no values
  expr3                                      (x1 q1 x2) q2 x3, q = and/or shown in the question
  equal, less, one_more                      a, b in 0..7
  add                                        a, b in 0..3 -> sum 0..6 (7 answer nodes)
  calc                                       a, op (+,-,x), b in 0..3 -> -3..9 (13 answer nodes)
  B1 B2 B3 B4                                bracket bridge of bridge.py (same questions, values as in bridge.py)
Input slots (same nodes for every rung): x1 x2 x3 q1 q2 (yes/no, +1/-1), n1..n4 (numbers, shown in the
representation under test), p1 p2 p3 (operator, one node per operator), shape (5 nodes, one per shape).
Representations of a number v in 0..7:  onehot (8 nodes, one per value)  |  magnitude (1 node, 2v/7-1)
                                          |  binary (3 nodes, +1/-1 digits).
Answers: one answer node per possible answer (true = +1, others -1); a question is right when every answer
node of that rung has the right sign. Mastery = every question of the rung right (exact).
Heads: every rung has its own answer nodes; they never share (round-two: one head per task beat a shared one).
A head reads: the input nodes its rung uses, and every hidden node that existed when its rung was being taught.
Work: connection uses. Every question put to the network (a training pass or a test) costs one use of every
connection the network has at that moment (all existing connections, whatever their strength).
"""
from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

OPS = {0: lambda x, y: x + y, 1: lambda x, y: x - y, 2: lambda x, y: x * y}
SHAPES4 = {
    0: lambda a, o1, b, o2, c, o3, d: OPS[o3](OPS[o2](OPS[o1](a, b), c), d),
    1: lambda a, o1, b, o2, c, o3, d: OPS[o3](OPS[o1](a, OPS[o2](b, c)), d),
    2: lambda a, o1, b, o2, c, o3, d: OPS[o1](a, OPS[o3](OPS[o2](b, c), d)),
    3: lambda a, o1, b, o2, c, o3, d: OPS[o1](a, OPS[o2](b, OPS[o3](c, d))),
    4: lambda a, o1, b, o2, c, o3, d: OPS[o2](OPS[o1](a, b), OPS[o3](c, d)),
}
SLOTS_BOOL = ["x1", "x2", "x3", "q1", "q2"]
SLOTS_NUM = ["n1", "n2", "n3", "n4"]
SLOTS_OP = ["p1", "p2", "p3"]
SHAPE_W = 5
REPS = ("onehot", "magnitude", "binary")
RUNGS = ["copy", "not", "and", "or", "same", "different", "expr3", "equal", "less", "one_more", "add", "calc",
         "B1", "B2", "B3", "B4"]


def num_width(rep):
    return {"onehot": 8, "magnitude": 1, "binary": 3}[rep]


def layout(rep):
    pos, p = {}, 0
    for s in SLOTS_BOOL:
        pos[s] = (p, 1); p += 1
    for s in SLOTS_NUM:
        pos[s] = (p, num_width(rep)); p += num_width(rep)
    for s in SLOTS_OP:
        pos[s] = (p, 3); p += 3
    pos["shape"] = (p, SHAPE_W); p += SHAPE_W
    return pos, p


def enc_num(v, rep):
    if rep == "onehot":
        r = np.zeros(8); r[v] = 1.0; return r
    if rep == "magnitude":
        return np.array([2.0 * v / 7.0 - 1.0])
    return np.array([1.0 if (v >> k) & 1 else -1.0 for k in range(3)])


def enc_bool(b):
    return 1.0 if b else -1.0


def raw_questions(rung):
    """list of (dict slot->value, answer) ; answer is a bool, or an int (value) for number answers"""
    Q = []
    if rung in ("copy", "not"):
        for a in (0, 1):
            Q.append((dict(x1=a), bool(a) if rung == "copy" else not a))
    elif rung in ("and", "or", "same", "different"):
        f = {"and": lambda a, b: a and b, "or": lambda a, b: a or b, "same": lambda a, b: a == b,
             "different": lambda a, b: a != b}[rung]
        for a, b in product((0, 1), repeat=2):
            Q.append((dict(x1=a, x2=b), bool(f(a, b))))
    elif rung == "expr3":
        for a, b, c, q1, q2 in product((0, 1), repeat=5):     # q = 0: and, 1: or
            u = (a and b) if q1 == 0 else (a or b)
            v = (u and c) if q2 == 0 else (u or c)
            Q.append((dict(x1=a, x2=b, x3=c, q1=q1, q2=q2), bool(v)))
    elif rung in ("equal", "less", "one_more"):
        f = {"equal": lambda a, b: a == b, "less": lambda a, b: a < b, "one_more": lambda a, b: b == a + 1}[rung]
        for a, b in product(range(8), repeat=2):
            Q.append((dict(n1=a, n2=b), bool(f(a, b))))
    elif rung == "add":
        for a, b in product(range(4), repeat=2):
            Q.append((dict(n1=a, n2=b), a + b))
    elif rung == "calc":
        for a, o, b in product(range(4), range(3), range(4)):
            Q.append((dict(n1=a, p1=o, n2=b), OPS[o](a, b)))
    elif rung == "B1":
        for a, o, b in product(range(3), range(3), range(3)):
            Q.append((dict(n1=a, p1=o, n2=b), OPS[o](a, b)))
    elif rung in ("B2", "B3"):
        shapes = (0,) if rung == "B2" else (0, 1)
        for a, o1, b, o2, c, s in product(range(3), range(3), range(3), range(3), range(3), shapes):
            v = OPS[o2](OPS[o1](a, b), c) if s == 0 else OPS[o1](a, OPS[o2](b, c))
            Q.append((dict(n1=a, p1=o1, n2=b, p2=o2, n3=c, shape=s), v))
    elif rung == "B4":
        for a, o1, b, o2, c, o3, d in product(range(2), range(3), range(2), range(3), range(2), range(3), range(2)):
            Q.append((dict(n1=a, p1=o1, n2=b, p2=o2, n3=c, p3=o3, n4=d, shape=0), SHAPES4[0](a, o1, b, o2, c, o3, d)))
    elif rung == "B5":
        for a, o1, b, o2, c, o3, d, sh in product(range(2), range(3), range(2), range(3), range(2), range(3), range(2), range(5)):
            Q.append((dict(n1=a, p1=o1, n2=b, p2=o2, n3=c, p3=o3, n4=d, shape=sh), SHAPES4[sh](a, o1, b, o2, c, o3, d)))
    else:
        raise ValueError(rung)
    return Q


ANS_RANGE = {"add": (0, 6), "calc": (-3, 9), "B1": (-4, 8), "B2": (-4, 8), "B3": (-4, 8), "B4": (-4, 8), "B5": (-4, 8)}


def build_rung(rung, rep):
    """-> X (n x nin), Y (n x o) in +-1, active input mask (nin,) """
    pos, nin = layout(rep)
    Q = raw_questions(rung)
    X = np.zeros((len(Q), nin))
    for r, (d, _) in enumerate(Q):
        for s, v in d.items():
            p, w = pos[s]
            if s in SLOTS_BOOL:
                X[r, p] = 1.0 if v else -1.0
            elif s in SLOTS_NUM:
                X[r, p:p + w] = enc_num(v, rep)
            elif s in SLOTS_OP:
                X[r, p + v] = 1.0
            else:
                X[r, p + v] = 1.0
    if rung in ANS_RANGE:
        lo, hi = ANS_RANGE[rung]
        Y = -np.ones((len(Q), hi - lo + 1))
        for r, (_, a) in enumerate(Q):
            Y[r, a - lo] = 1.0
    else:
        Y = np.array([[1.0 if a else -1.0] for _, a in Q])
    active = X.std(0) > 1e-9
    return X, Y, active


ADAM_B = (0.9, 0.999)


class Climber:
    """One growing network: single hidden layer, every rung adds heads (and maybe hidden nodes)."""

    def __init__(self, nin, rng, rate_small=0.01, rate_big=0.004):
        self.nin, self.rng = nin, rng
        self.H = 0
        self.O = 0
        self.Wih = np.zeros((nin, 0)); self.bh = np.zeros(0); self.Mih = np.zeros((nin, 0))
        self.Who = np.zeros((0, 0)); self.Mho = np.zeros((0, 0))
        self.Wio = np.zeros((nin, 0)); self.Mio = np.zeros((nin, 0)); self.bo = np.zeros(0)
        self.th = np.zeros(0, bool)      # hidden node trainable
        self.to = np.zeros(0, bool)      # head node trainable
        self.rung_of_hidden = []
        self.alive = np.zeros(0, bool)
        self.heads = {}                  # rung -> (start, stop)
        self.data = {}                   # rung -> (X, Y, active)
        self.work = 0.0
        self.rate_small, self.rate_big = rate_small, rate_big
        self.log = []

    # ----- structure
    def n_conn(self):
        return int(self.Mih.sum() + self.Mho.sum() + self.Mio.sum())

    def add_head(self, rung, X, Y, active):
        o = Y.shape[1]
        self.data[rung] = (X, Y, active)
        s = self.O
        self.heads[rung] = (s, s + o)
        self.O += o
        self.Who = np.hstack([self.Who, np.zeros((self.H, o))])
        mho = np.zeros((self.H, o))                 # reads every existing hidden node (they are the earlier rungs' and its own)
        mho[:, :] = 1.0
        mho[~self.alive, :] = 0.0
        self.Mho = np.hstack([self.Mho, mho])
        self.Wio = np.hstack([self.Wio, self.rng.normal(0, 0.1, (self.nin, o)) * active[:, None]])
        self.Mio = np.hstack([self.Mio, np.repeat(active[:, None].astype(float), o, 1)])
        self.bo = np.concatenate([self.bo, np.zeros(o)])
        self.to = np.concatenate([self.to, np.ones(o, bool)])

    def add_hidden(self, k, rung, resid_rows=None):
        """k new hidden nodes for `rung`; incoming from the inputs the rung uses; each lined up (best of 24
        random candidates by correlation with the current error) when resid is given. New nodes are read only
        by heads of this rung and later ones (earlier heads never see them: they were taught without them)."""
        X, Y, active = self.data[rung]
        s, e = self.heads[rung]
        for _ in range(k):
            best, bestc = None, -1
            res = resid_rows
            for _c in range(24):
                w = self.rng.normal(0, 0.7, self.nin) * active
                b = float(self.rng.normal(0, 0.3))
                h = np.tanh(X @ w + b)
                if res is None:
                    best = (w, b); break
                hc = h - h.mean()
                c = np.sqrt((((hc[:, None] * (res - res.mean(0))).sum(0)) ** 2).sum()) / (np.linalg.norm(hc) + 1e-9)
                if c > bestc:
                    bestc, best = c, (w, b)
            w, b = best
            self.Wih = np.hstack([self.Wih, w[:, None]])
            self.Mih = np.hstack([self.Mih, active[:, None].astype(float)])
            self.bh = np.append(self.bh, b)
            self.th = np.append(self.th, True)
            self.rung_of_hidden.append(rung)
            self.alive = np.append(self.alive, True)
            m = np.zeros((1, self.O)); m[0, s:] = 1.0        # this rung's heads and later heads (later added)
            self.Who = np.vstack([self.Who, np.zeros((1, self.O))])
            self.Mho = np.vstack([self.Mho, m])
            self.H += 1

    # ----- computation
    def forward(self, X):
        Hh = np.tanh(X @ (self.Wih * self.Mih) + self.bh) if self.H else np.zeros((len(X), 0))
        out = Hh @ (self.Who * self.Mho) + X @ (self.Wio * self.Mio) + self.bo
        return Hh, out

    def rung_ok(self, rung):
        X, Y, _ = self.data[rung]
        s, e = self.heads[rung]
        _, out = self.forward(X)
        return ((out[:, s:e] > 0) == (Y > 0)).all(1)


    def prune(self, rung, floor=0.02):
        """After `rung` is mastered: remove its own connections (its answer nodes' reads, the input links of the
        hidden nodes it added) as long as the rung stays exactly right; halve the batch on failure. Earlier answer
        nodes never read this rung's nodes, so nothing else can change. Every test is counted in work."""
        s, e = self.heads[rung]
        own = [h for h, r in enumerate(self.rung_of_hidden) if r == rung]
        X, Y, _ = self.data[rung]
        def cands():
            L = []
            for i in range(self.nin):
                for o in range(s, e):
                    if self.Mio[i, o]: L.append(("io", i, o, abs(self.Wio[i, o]) * np.abs(X[:, i]).mean()))
            for h in range(self.H):
                if not self.alive[h]: continue
                a = np.tanh(X @ (self.Wih[:, h] * self.Mih[:, h]) + self.bh[h]) if True else None
                for o in range(s, e):
                    if self.Mho[h, o]: L.append(("ho", h, o, abs(self.Who[h, o]) * np.abs(a).mean()))
            for h in own:
                for i in range(self.nin):
                    if self.Mih[i, h]: L.append(("ih", i, h, abs(self.Wih[i, h]) * np.abs(X[:, i]).mean()))
            return sorted(L, key=lambda c: c[3])
        def setm(c, val):
            k, a, b = c[0], c[1], c[2]
            M = {"io": self.Mio, "ho": self.Mho, "ih": self.Mih}[k]
            M[a, b] = val
        def ok():
            self.work += len(X) * self.n_conn()
            return self.rung_ok(rung).all()
        frac = 0.5
        while frac >= floor:
            L = cands()
            if not L: break
            n = max(1, int(len(L) * frac))
            sel = L[:n]
            for c in sel: setm(c, 0.0)
            if ok():
                continue
            for c in sel: setm(c, 1.0)
            frac /= 2
        # hidden nodes of this rung nobody reads any more are dropped (their inputs too)
        for h in own:
            if not self.Mho[h, :].any():
                self.alive[h] = False
                self.Mih[:, h] = 0.0

    def freeze_all(self):
        self.th[:] = False
        self.to[:] = False

    def thaw_heads(self, rung):
        s, e = self.heads[rung]
        self.to[s:e] = True

    # ----- training of the rungs listed in `rungs` (loss only on their own heads)
    def fit(self, new_rung, rungs, max_steps, rate, grow=True, window=200, gain=0.03, chunk_cap=64,
            max_new=200, revisit=None, test_every=100, hidden_cap=None, restore_grow=True):
        """Train until `new_rung` is mastered or steps run out. `rungs` start as the training set (plus
        slipped older rungs when `revisit` is a list of older rungs to test every `test_every` steps).
        Returns dict(steps, mastered, new_nodes)."""
        active_r = [new_rung]
        parts = lambda: [(r, *self.data[r][:2]) for r in active_r]
        n_new = 0
        step = 0
        m = {}; v = {}
        names = ["Wih", "bh", "Who", "Wio", "bo"]

        def reset_adam():
            for n in names:
                m[n] = np.zeros_like(getattr(self, n)); v[n] = np.zeros_like(getattr(self, n))
        reset_adam()
        t_adam = 0
        last_loss, loss_win_start = None, None
        win_start_step = 0
        rate_now = rate
        while step < max_steps:
            Xs = np.vstack([p[1] for p in parts()])
            mask_rows = np.zeros((len(Xs), self.O))
            Ys = np.zeros((len(Xs), self.O))
            wrow = np.zeros(len(Xs))
            i0 = 0
            for r, X, Y in parts():
                s, e = self.heads[r]
                n = len(X)
                mask_rows[i0:i0 + n, s:e] = 1.0
                Ys[i0:i0 + n, s:e] = Y
                wrow[i0:i0 + n] = 1.0 / n
                i0 += n
            Hh = np.tanh(Xs @ (self.Wih * self.Mih) + self.bh) if self.H else np.zeros((len(Xs), 0))
            out = Hh @ (self.Who * self.Mho) + Xs @ (self.Wio * self.Mio) + self.bo
            self.work += len(Xs) * self.n_conn()
            diff = (out - Ys) * mask_rows
            loss = 0.5 * float((wrow[:, None] * diff ** 2).sum()) / len(active_r)
            # exact mastery of the new rung and of every rung in the training set
            ok_all = True
            i0 = 0
            for r, X, Y in parts():
                n = len(X); s, e = self.heads[r]
                if not ((out[i0:i0 + n, s:e] > 0) == (Y > 0)).all():
                    ok_all = False
                i0 += n
            newX, newY = self.data[new_rung][:2]
            if ok_all:
                if revisit is None:
                    return dict(steps=step, mastered=True, new_nodes=n_new)
                slipped = []
                for r in revisit:
                    self.work += len(self.data[r][0]) * self.n_conn()
                    if not self.rung_ok(r).all():
                        slipped.append(r)
                if not slipped:
                    return dict(steps=step, mastered=True, new_nodes=n_new)
                active_r = [new_rung] + slipped
                for r in slipped:
                    self.thaw_heads(r)
                reset_adam(); t_adam = 0
                loss_win_start, win_start_step = None, step
                continue
            # backward
            d = wrow[:, None] * diff / len(active_r)
            gWio = (Xs.T @ d) * self.Mio
            gbo = d.sum(0)
            if self.H:
                gWho = (Hh.T @ d) * self.Mho
                dh = (d @ (self.Who * self.Mho).T) * (1 - Hh ** 2)
                gWih = (Xs.T @ dh) * self.Mih
                gbh = dh.sum(0)
            else:
                gWho = np.zeros_like(self.Who); gWih = np.zeros_like(self.Wih); gbh = np.zeros(0)
            g = dict(Wih=gWih * self.th[None, :], bh=gbh * self.th, Who=gWho * self.to[None, :],
                     Wio=gWio * self.to[None, :], bo=gbo * self.to)
            t_adam += 1
            for n in names:
                m[n] = ADAM_B[0] * m[n] + (1 - ADAM_B[0]) * g[n]
                v[n] = ADAM_B[1] * v[n] + (1 - ADAM_B[1]) * g[n] ** 2
                upd = rate_now * (m[n] / (1 - ADAM_B[0] ** t_adam)) / (np.sqrt(v[n] / (1 - ADAM_B[1] ** t_adam)) + 1e-8)
                setattr(self, n, getattr(self, n) - upd)
            step += 1
            # stall -> grow
            if grow and (restore_grow or active_r == [new_rung]) and step - win_start_step >= window:
                if loss_win_start is not None and (loss_win_start - loss) < gain * loss_win_start:
                    if n_new < max_new and (hidden_cap is None or self.H < hidden_cap):
                        k = min(chunk_cap, max(1, n_new // 2))
                        resid = np.zeros((len(newX), self.heads[new_rung][1] - self.heads[new_rung][0]))
                        _, o2 = self.forward(newX)
                        s, e = self.heads[new_rung]
                        resid = o2[:, s:e] - newY
                        self.add_hidden(k, new_rung, resid)
                        n_new += k
                        # new hidden gets trainable, heads of new rung reads it (Mho row set in add_hidden)
                        for n in names:
                            m[n] = np.zeros_like(getattr(self, n)); v[n] = np.zeros_like(getattr(self, n))
                        t_adam = 0
                loss_win_start, win_start_step = loss, step
            elif loss_win_start is None:
                loss_win_start, win_start_step = loss, step
        return dict(steps=step, mastered=False, new_nodes=n_new)


def climb(rep, seed, rungs=RUNGS, mode="freeze", max_steps=None, verbose=False, rate=None, until=None, prune=False, restore_grow=True):
    """Teach `rungs` in order to ONE network. mode: 'freeze' (freeze everything taught before, new rungs read it)
    or 'plain' (nothing frozen; older rungs revisited only when they slip)."""
    rng = np.random.default_rng(seed)
    pos, nin = layout(rep)
    net = Climber(nin, rng)
    rows = []
    taught = []
    for r in rungs:
        X, Y, active = build_rung(r, rep)
        net.add_head(r, X, Y, active)
        if mode == "freeze":
            net.freeze_all()
            net.thaw_heads(r)
        else:
            net.th[:] = True
            net.thaw_heads(r)
        w0 = net.work
        big = len(X) > 100
        ms = (max_steps or {}).get(r, 40000 if big else 6000) if isinstance(max_steps, dict) else (max_steps or (40000 if big else 6000))
        rt = rate or (net.rate_big if big else net.rate_small)
        H0 = net.H
        res = net.fit(r, [r], ms, rt, revisit=(list(taught) if mode == "plain" else None), restore_grow=restore_grow)
        if prune and res["mastered"]:
            net.prune(r)
        row = dict(rung=r, mastered=res["mastered"], steps=res["steps"], new_nodes=net.H - H0, hidden=int(net.alive.sum()),
                   conn=net.n_conn(), work=net.work - w0, n_q=len(X))
        # verification pass (free, not part of the work): every rung so far still right?
        kept = {q: float(net.rung_ok(q).mean()) for q in taught + [r]}
        row["kept"] = {q: round(k, 4) for q, k in kept.items()}
        row["all_kept"] = bool(all(k == 1.0 for k in kept.values()))
        rows.append(row)
        if verbose:
            print(row, flush=True)
        if not res["mastered"]:
            # keep going anyway so later rungs are measured (rung stays as it ended); record
            pass
        taught.append(r)
        if until and r == until:
            break
    return net, rows


def scratch(rep, rung, seed, **kw):
    """The same rung taught to a fresh network by itself with the same rule. -> row"""
    net, rows = climb(rep, seed, rungs=[rung], **kw)
    return rows[0]


if __name__ == "__main__":
    import json, time
    rep = sys.argv[1] if len(sys.argv) > 1 else "onehot"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    mode = sys.argv[3] if len(sys.argv) > 3 else "freeze"
    t = time.time()
    net, rows = climb(rep, seed, mode=mode, verbose=True)
    print("time", time.time() - t)
