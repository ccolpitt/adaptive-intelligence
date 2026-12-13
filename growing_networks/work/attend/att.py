"""attend (round 9): an attention step over the window of recent symbols, in the arithmetic language. PRIVATE CODE (numpy, exact gradients).
Sentences are read one symbol at a time; to give the answer the network looks at the window of the last W symbols (lag 0 = the symbol just read,
lag j = j symbols earlier; symbols before the start are PAD, with a zero vector, and are masked out of the softmax).
One shared vector of d numbers per symbol (E). Only the last symbol of every sentence is the target, as in round eight.

THE PART (attention head r, all of it written by hand, nothing learned about its form):
    u_j     = E[symbol at lag j]                                  (d numbers)
    query   q = Wq[r] u_0                                         (dk numbers; from the current symbol)
    key_j   = Wk[r] u_j + lagcode(j)                              (dk numbers; from the symbol and from its distance)
    score_j = q . key_j                                           (a product of two vectors)
    a_j     = softmax_j(score_j)  over the unmasked window slots  (shares that add up to one)
    c_r     = sum_j a_j u_j                                       (the earlier symbols' vectors passed along in those shares)
  The same Wq, Wk at every window slot ("reuse"); `sep=True` gives each slot its own Wk (arm 'separate').
  lagcode: 'lin' = j * Lg[r] (one learned vector times the distance j: defined for any lag, so it extends to longer sentences);
           'onehot' = a learned vector Lo[r, j] per lag (starts at zero; lags never trained keep zero); 'none'.
Hidden neurons: z_i = b_i + u_0 . W0[:, i] + sum_r Mc[r,i] c_r . Wc[r][:, i] + Mw_i * sum_{j>=1} u_j . Wj[j][:, i]; h = tanh z;
 output softmax(h Wo + bo) over answer classes.  Mw_i = 1 means neuron i also reads every window slot directly (a plain window neuron,
 as in round eight's window network, 'win').  Mc[r,i] = 1 means neuron i reads head r.
Compute per question (multiply-adds): per head: d*dk (query) + W*d*dk (keys) + W*dk (lag code) + W*dk (scores) + W (softmax, counted as one each)
 + W*d (weighted sum); per neuron: d (current symbol) + d*sum Mc + Mw*d*(W-1); output: nact*C.  Training: 3 times a forward pass per question per step;
 each mastery check is one forward pass (as in rounds seven and eight).
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import numpy as np

KINDS = ["less", "add", "sub", "next", "max"]
LT, PLUS, MINUS, NEXT, MAX, EQ, TT, FF, BOS, PAD = 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
NSYM = 32
ANSWERS = list(range(22)) + [TT, FF]


# ---------------------------------------------------------------- sentences (same as round eight)
def sentences(kind, nmax=8):
    rows = []
    if kind == "next":
        for a in range(nmax - 1):
            rows.append([BOS, NEXT, a, EQ, a + 1])
    elif kind == "add3":
        for a in range(nmax):
            for b in range(nmax):
                for c in range(nmax):
                    rows.append([BOS, a, PLUS, b, PLUS, c, EQ, a + b + c])
    else:
        for a in range(nmax):
            for b in range(nmax):
                if kind == "less":
                    rows.append([BOS, a, LT, b, EQ, TT if a < b else FF])
                elif kind == "add":
                    rows.append([BOS, a, PLUS, b, EQ, a + b])
                elif kind == "sub" and a >= b:
                    rows.append([BOS, a, MINUS, b, EQ, a - b])
                elif kind == "max":
                    rows.append([BOS, MAX, a, b, EQ, max(a, b)])
    return pad_rows(rows)


def pad_rows(rows, L=None):
    L = L or max(len(r) for r in rows)
    out = np.full((len(rows), L), PAD, int)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


def stack(*arrs):
    L = max(a.shape[1] for a in arrs)
    out = []
    for a in arrs:
        b = np.full((a.shape[0], L), PAD, int)
        b[:, :a.shape[1]] = a
        out.append(b)
    return np.concatenate(out)


def all_rows(kinds, nmax=8):
    return stack(*[sentences(k, nmax) for k in kinds])


def split(rows, rng, frac=1 / 3):
    n = len(rows)
    k = int(round(n * frac))
    p = rng.permutation(n)
    return rows[np.sort(p[k:])], rows[np.sort(p[:k])]


def split_by_kind(kinds, rng, nmax=8, frac=1 / 3):
    tr, hb, kt, kh = [], [], [], []
    for k in kinds:
        a, b = split(sentences(k, nmax), rng, frac)
        tr.append(a); hb.append(b); kt += [k] * len(a); kh += [k] * len(b)
    return stack(*tr), stack(*hb), np.array(kt), np.array(kh)


def lengths(S):
    return (S != PAD).sum(1)


def last_of(S):
    return S[np.arange(len(S)), lengths(S) - 1]


def make_windows(S, W):
    """The question for the last symbol: window of W symbols ending at the symbol before it (the '='). ids[:, j] = symbol at lag j."""
    n = len(S)
    ln = lengths(S)
    cur = ln - 2                       # index of the symbol just read when the answer is predicted
    ids = np.full((n, W), PAD, int)
    for j in range(W):
        idx = cur - j
        ok = idx >= 0
        ids[ok, j] = S[np.arange(n)[ok], idx[ok]]
    return ids, last_of(S)


# ---------------------------------------------------------------- the network
class Net:
    def __init__(self, h, d, rng, classes, W, heads=0, dk=2, lag="lin", sep=False, win=False, wscale=0.5, qscale=0.5):
        self.d, self.W, self.dk, self.lag, self.sep = d, W, dk, lag, sep
        self.classes = list(classes)
        self.cmap = -np.ones(NSYM, int)
        self.cmap[self.classes] = np.arange(len(self.classes))
        self.rng = rng
        self.qscale, self.wscale = qscale, wscale
        self.E = rng.normal(0, 0.5, (NSYM, d)); self.E[PAD] = 0
        self.W0 = rng.normal(0, wscale, (d, h))
        self.Wj = rng.normal(0, wscale, (max(W - 1, 1), d, h))
        self.b = np.zeros(h)
        self.Wo = rng.normal(0, 0.3, (h, len(self.classes)))
        self.bo = np.zeros(len(self.classes))
        self.Mw = np.full(h, 1.0 if win else 0.0)
        H = heads
        self.Wq = rng.normal(0, qscale, (H, dk, d))
        self.Wk = rng.normal(0, qscale, (H, W if sep else 1, dk, d))
        self.Lg = rng.normal(0, 0.3, (H, dk)) if lag == "lin" else np.zeros((H, dk))
        self.Lo = np.zeros((H, W, dk))
        self.Wc = rng.normal(0, wscale, (H, d, h))
        self.Mc = np.ones((H, h)) if H else np.zeros((0, h))
        self.compute = 0.0
        self.steps = 0

    @property
    def h(self): return self.W0.shape[1]

    @property
    def H(self): return self.Wq.shape[0]

    # parameters that are trained, by name
    NAMES = ["E", "W0", "Wj", "b", "Wo", "bo", "Wq", "Wk", "Lg", "Lo", "Wc"]
    DECAY = ["E", "W0", "Wj", "Wq", "Wk", "Wc"]

    def pnames(self):
        names = ["E", "W0", "b", "Wo", "bo"]
        if self.Mw.any(): names.append("Wj")
        if self.H:
            names += ["Wq", "Wk", "Wc"]
            if self.lag == "lin": names.append("Lg")
            if self.lag == "onehot": names.append("Lo")
        return names

    # ---- forward
    def forward(self, ids, keep=False):
        N, W = ids.shape
        valid = ids != PAD
        U = self.E[ids]                                                # (N,W,d)
        z = U[:, 0] @ self.W0 + self.b
        if self.Mw.any():
            for j in range(1, W):
                z = z + (U[:, j] @ self.Wj[j - 1]) * self.Mw
        cache = {"U": U, "valid": valid, "att": []}
        lagv = np.arange(W, dtype=float)
        for r in range(self.H):
            q = U[:, 0] @ self.Wq[r].T                                  # (N,dk)
            if self.sep:
                K = np.stack([U[:, j] @ self.Wk[r, j].T for j in range(W)], 1)
            else:
                K = U @ self.Wk[r, 0].T                                 # (N,W,dk)
            if self.lag == "lin": K = K + lagv[None, :, None] * self.Lg[r][None, None, :]
            if self.lag == "onehot": K = K + self.Lo[r][None]
            s = np.einsum("nk,nwk->nw", q, K)
            s = np.where(valid, s, -1e30)
            s = s - s.max(1, keepdims=True)
            a = np.exp(s) * valid
            a = a / a.sum(1, keepdims=True)
            c = np.einsum("nw,nwd->nd", a, U)
            z = z + (c @ self.Wc[r]) * self.Mc[r]
            cache["att"].append((q, K, a, c))
        hid = np.tanh(z)
        lg = hid @ self.Wo + self.bo
        if keep:
            return hid, lg, cache
        return hid, lg, None

    def predict(self, ids):
        return np.array(self.classes)[self.forward(ids)[1].argmax(1)]

    def acc(self, ids, y):
        return float((self.predict(ids) == y).mean())

    def loss(self, ids, y):
        lg = self.forward(ids)[1]
        lg = lg - lg.max(1, keepdims=True)
        lp = lg - np.log(np.exp(lg).sum(1, keepdims=True))
        return float(-lp[np.arange(len(y)), self.cmap[y]].mean())

    def shares(self, ids):
        """Shares a_j of every head: list over heads of (N,W)."""
        return [a for (_, _, a, _) in self.forward(ids, keep=True)[2]["att"]]

    # ---- gradient
    def grads(self, ids, y, wd=0.0):
        N, W = ids.shape
        hid, lg, ca = self.forward(ids, keep=True)
        lg = lg - lg.max(1, keepdims=True)
        P = np.exp(lg); P /= P.sum(1, keepdims=True)
        dl = P.copy(); dl[np.arange(N), self.cmap[y]] -= 1.0; dl /= N
        g = {"Wo": hid.T @ dl, "bo": dl.sum(0)}
        dz = (dl @ self.Wo.T) * (1 - hid ** 2)
        U, valid = ca["U"], ca["valid"]
        gU = np.zeros_like(U)
        g["b"] = dz.sum(0)
        g["W0"] = U[:, 0].T @ dz
        gU[:, 0] += dz @ self.W0.T
        gWj = np.zeros_like(self.Wj)
        if self.Mw.any():
            for j in range(1, W):
                gWj[j - 1] = (U[:, j].T @ dz) * self.Mw
                gU[:, j] += dz @ (self.Wj[j - 1] * self.Mw).T
        g["Wj"] = gWj
        gWq = np.zeros_like(self.Wq); gWk = np.zeros_like(self.Wk); gLg = np.zeros_like(self.Lg)
        gLo = np.zeros_like(self.Lo); gWc = np.zeros_like(self.Wc)
        lagv = np.arange(W, dtype=float)
        for r in range(self.H):
            q, K, a, c = ca["att"][r]
            gWc[r] = (c.T @ dz) * self.Mc[r]
            dc = dz @ (self.Wc[r] * self.Mc[r]).T                        # (N,d)
            gU += a[:, :, None] * dc[:, None, :]
            da = np.einsum("nwd,nd->nw", U, dc)
            ds = a * (da - (a * da).sum(1, keepdims=True))
            dq = np.einsum("nw,nwk->nk", ds, K)
            dK = ds[:, :, None] * q[:, None, :]
            gWq[r] = dq.T @ U[:, 0]
            gU[:, 0] += dq @ self.Wq[r]
            if self.sep:
                for j in range(W):
                    gWk[r, j] = dK[:, j].T @ U[:, j]
                    gU[:, j] += dK[:, j] @ self.Wk[r, j]
            else:
                gWk[r, 0] = np.einsum("nwk,nwd->kd", dK, U)
                gU += dK @ self.Wk[r, 0]
            if self.lag == "lin": gLg[r] = np.einsum("nwk,w->k", dK, lagv)
            if self.lag == "onehot": gLo[r] = dK.sum(0)
        g.update({"Wq": gWq, "Wk": gWk, "Lg": gLg, "Lo": gLo, "Wc": gWc})
        gE = np.zeros_like(self.E)
        np.add.at(gE, ids, gU)
        gE[PAD] = 0
        g["E"] = gE
        if wd:
            for p in self.DECAY:
                g[p] = g[p] + wd * getattr(self, p)
        return g, float(-np.log(P[np.arange(N), self.cmap[y]] + 1e-300).mean())

    # ---- cost
    def question_cost(self):
        d, W, dk = self.d, self.W, self.dk
        per_head = d * dk + W * d * dk + W * dk + W * dk + W + W * d
        hid = d * self.h + d * self.Mc.sum() + self.Mw.sum() * d * (W - 1)
        return self.H * per_head + hid + self.h * len(self.classes)

    def stored(self):
        d, W, dk, C = self.d, self.W, self.dk, len(self.classes)
        per_head = dk * d + (W if self.sep else 1) * dk * d + (dk if self.lag == "lin" else W * dk if self.lag == "onehot" else 0)
        return int(self.H * per_head + self.h * (d + 1) + self.Mc.sum() * d + self.Mw.sum() * d * (W - 1) + self.h * C + C)

    # ---- training: full-batch Adam on the last-symbol loss; returns the step at which every sentence was right, else None
    def train(self, ids, y, max_steps, lr=0.03, wd=0.0, check=10, stop=True, names=None):
        names = names or self.pnames()
        if not hasattr(self, "_adam"):
            self._adam = ({p: np.zeros_like(getattr(self, p)) for p in self.NAMES}, {p: np.zeros_like(getattr(self, p)) for p in self.NAMES}, 0)
        m, v, t0 = self._adam
        done = None
        for tl in range(1, max_steps + 1):
            t_ = t0 + tl
            g, _ = self.grads(ids, y, wd)
            self.compute += 3.0 * len(y) * self.question_cost()
            self.steps += 1
            for p in names:
                m[p] = 0.9 * m[p] + 0.1 * g[p]
                v[p] = 0.999 * v[p] + 0.001 * g[p] ** 2
                setattr(self, p, getattr(self, p) - lr * (m[p] / (1 - 0.9 ** t_)) / (np.sqrt(v[p] / (1 - 0.999 ** t_)) + 1e-8))
            if tl % check == 0:
                self.compute += len(y) * self.question_cost()
                if done is None and self.acc(ids, y) >= 1.0:
                    done = tl
                    self.done_compute = self.compute
                    if stop:
                        self._adam = (m, v, t_)
                        return done
        self._adam = (m, v, t0 + max_steps)
        return done

    # ---- growth (used by the growing arms): add a neuron (reads current symbol, optionally window, and every head) or a head
    def _grow_adam(self):
        # the optimiser's running numbers are reset for simplicity when the shape changes
        if hasattr(self, "_adam"): del self._adam

    def add_neuron(self, win=False, scale=0.1):
        rng, d, W = self.rng, self.d, self.W
        self.W0 = np.concatenate([self.W0, rng.normal(0, self.wscale, (d, 1))], 1)
        self.Wj = np.concatenate([self.Wj, rng.normal(0, self.wscale, (self.Wj.shape[0], d, 1))], 2)
        self.Wc = np.concatenate([self.Wc, rng.normal(0, self.wscale, (self.H, d, 1))], 2)
        self.Mc = np.concatenate([self.Mc, np.ones((self.H, 1))], 1)
        self.Mw = np.concatenate([self.Mw, [1.0 if win else 0.0]])
        self.b = np.concatenate([self.b, [0.0]])
        self.Wo = np.concatenate([self.Wo, rng.normal(0, scale, (1, len(self.classes)))], 0)
        self._grow_adam()

    def add_head(self, scale=0.1):
        rng, d, W, dk = self.rng, self.d, self.W, self.dk
        self.Wq = np.concatenate([self.Wq, rng.normal(0, self.qscale, (1, dk, d))], 0)
        self.Wk = np.concatenate([self.Wk, rng.normal(0, self.qscale, (1, W if self.sep else 1, dk, d))], 0)
        self.Lg = np.concatenate([self.Lg, (rng.normal(0, 0.3, (1, dk)) if self.lag == "lin" else np.zeros((1, dk)))], 0)
        self.Lo = np.concatenate([self.Lo, np.zeros((1, W, dk))], 0)
        self.Wc = np.concatenate([self.Wc, rng.normal(0, scale, (1, d, self.h))], 0)
        self.Mc = np.concatenate([self.Mc, np.ones((1, self.h))], 0)
        self._grow_adam()


def gradcheck(seed=0, **kw):
    rng = np.random.default_rng(seed)
    S = all_rows(KINDS)
    ids, y = make_windows(S, 6)
    sel = rng.choice(len(y), 40, replace=False)
    ids, y = ids[sel], y[sel]
    worst = 0.0
    for cfg in [dict(heads=2, dk=3, lag="lin", sep=False, win=False), dict(heads=2, dk=3, lag="onehot", sep=True, win=True),
                dict(heads=0, win=True)]:
        net = Net(5, 4, rng, sorted(set(y.tolist())), 6, **cfg)
        net.Lo = rng.normal(0, 0.3, net.Lo.shape)
        g, _ = net.grads(ids, y, wd=0.0)
        for p in net.pnames():
            arr = getattr(net, p)
            flat = arr.reshape(-1)
            gflat = g[p].reshape(-1)
            for i in rng.choice(len(flat), min(6, len(flat)), replace=False):
                if p == "E" and (i // net.d) == PAD: continue
                if p in ("Wc",) and False: continue
                old = flat[i]; eps = 1e-5
                flat[i] = old + eps; lp = net.loss(ids, y)
                flat[i] = old - eps; lm = net.loss(ids, y)
                flat[i] = old
                num = (lp - lm) / (2 * eps)
                err = abs(num - gflat[i]) / max(1e-7, abs(num) + abs(gflat[i]))
                worst = max(worst, err if abs(num) + abs(gflat[i]) > 1e-8 else 0.0)
    return worst


if __name__ == "__main__":
    print("worst relative gradient error against finite difference:", gradcheck())
