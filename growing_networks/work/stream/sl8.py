"""stream (round 8): arithmetic sentences read ONE SYMBOL AT A TIME, the next symbol predicted at every step.
PRIVATE CODE (numpy, back-propagation through time); it is not network 0.3's run_stream.
Why private: run_stream is a general graph engine and slow for 235 sentences x many sizes x masks of delayed links.

Symbols (ids): 0..21 numbers (digits 0..7 are the only numbers that appear as inputs in the two-term language;
8..21 only as answers), 22 '<', 23 '+', 24 '-', 25 'next', 26 'max', 27 '=', 28 T, 29 F, 30 BOS (start of sentence),
31 PAD (no symbol; its vector is fixed at zero).  One learned vector (d numbers) per symbol, shared by every step.
A sentence is a row of ids: [BOS, a, op, b, =, answer]  (next: [BOS, next, a, =, answer]; max: [BOS, max, a, b, =, answer];
add3: [BOS, a, +, b, +, c, =, d]).  At step t the network reads symbol t and gives a probability for symbol t+1.

The network (one hidden layer of tanh neurons) at step t computes, for hidden neuron i:
    z_i = bias_i + (vector of current symbol) . W0[:, i]
          + sum over lags j=1..K with the window link (j, i) present:   (vector of symbol t-j) . Wj[j][:, i]     [delayed INPUT link]
          + sum over neurons m with the recurrent link (m -> i) present:  h_m(t-1) * Wh[m, i]                       [delayed HIDDEN link]
    h_i = tanh(z_i);   output = softmax(h . Wo + bo) over the classes.
Presence of a delayed link is a 0/1 mask; an absent link costs nothing and is never trained.
  'own'   : recurrent mask = identity (each neuron keeps its own last value)
  'full'  : recurrent mask = all ones (every neuron reads every neuron's last value)
  'win k' : delayed input links for lags 1..k on every neuron (so the network sees k+1 symbols), no hidden links
  'none'  : no delayed link at all
Work (multiply-adds actually performed): per sentence per step read: d*h (current symbol) + d*(number of present input links)
+ (number of present hidden links) + h*(number of classes) at each step where an output is used.  Training counts a step as
3 times forward (forward plus two for the backward pass).  Each mastery test (every 10 steps) counts as one forward pass.
"""
from __future__ import annotations
import numpy as np

KINDS = ["less", "add", "sub", "next", "max"]
LT, PLUS, MINUS, NEXT, MAX, EQ, TT, FF, BOS, PAD = 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
NSYM = 32
ANSWERS = list(range(22)) + [TT, FF]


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


def split_by_kind(kinds, rng, nmax=8):
    tr, hb = [], []
    for k in kinds:
        a, b = split(sentences(k, nmax), rng)
        tr.append(a)
        hb.append(b)
    return stack(*tr), stack(*hb)


def lengths(S):
    return (S != PAD).sum(1)


def classes_of(rows, last_only=False):
    if last_only:
        return sorted(set(S_last(rows).tolist()))
    return sorted(set(rows[:, 1:][rows[:, 1:] != PAD].tolist()))


def S_last(S):
    return S[np.arange(len(S)), lengths(S) - 1]


def entropy_table(S):
    """Best possible mean loss (nats) at each position and which positions are determined, for sentences S taken as
    equally likely.  Position t means: given symbols 0..t, the loss on symbol t+1.  Returns (entropy[t], determined[t], count[t])
    where entropy is averaged over the sentences that reach position t and determined[t] is a 0/1 per sentence array."""
    n, L = S.shape
    ln = lengths(S)
    ent = np.zeros(L - 1)
    cnt = np.zeros(L - 1)
    det = np.zeros((n, L - 1), bool)
    for t in range(L - 1):
        groups = {}
        for i in range(n):
            if ln[i] > t + 1:
                groups.setdefault(tuple(S[i, :t + 1]), []).append(i)
        for key, idx in groups.items():
            nxt = S[idx, t + 1]
            vals, c = np.unique(nxt, return_counts=True)
            p = c / c.sum()
            h = -(p * np.log(p)).sum()
            ent[t] += h * len(idx)
            cnt[t] += len(idx)
            if len(vals) == 1:
                det[idx, t] = True
    return ent / np.maximum(cnt, 1), det, cnt


class Net:
    NAMES = ["E", "W0", "Wj", "Wh", "b", "Wo", "bo"]

    def __init__(self, h, d, rng, classes, K=0, rec=None, win=0, wscale=0.5):
        """rec: None, 'own' or 'full'; win: number of lags with delayed input links (0 = none); K: capacity for lags."""
        self.d, self.classes = d, list(classes)
        self.K = max(K, win)
        self.cmap = -np.ones(NSYM, int)
        self.cmap[self.classes] = np.arange(len(self.classes))
        self.E = rng.normal(0, 0.5, (NSYM, d))
        self.E[PAD] = 0
        self.W0 = rng.normal(0, wscale, (d, h))
        self.Wj = rng.normal(0, wscale, (max(self.K, 1), d, h))
        self.Wh = rng.normal(0, 0.3, (h, h))
        self.b = np.zeros(h)
        self.Wo = rng.normal(0, 0.3, (h, len(self.classes)))
        self.bo = np.zeros(len(self.classes))
        self.Mj = np.zeros((max(self.K, 1), h))          # delayed input links present (lag j+1, neuron i)
        self.Mh = np.zeros((h, h))                       # delayed hidden links present (m -> i)
        self.Mj[:win] = 1.0
        if rec == "own":
            self.Mh = np.eye(h)
        elif rec == "full":
            self.Mh = np.ones((h, h))
        self.compute = 0.0
        self.steps = 0
        self.act = np.ones(h)                            # 1 for a hidden neuron that exists (growth code switches neurons on)
        self._adam = None

    @property
    def h(self):
        return self.W0.shape[1]

    @property
    def nact(self):
        return int(self.act.sum())

    # ---- forward over all steps; returns lists of hidden states and the probabilities
    def forward(self, S):
        n, L = S.shape
        X = S[:, :-1]
        T = L - 1
        Eg = self.E[X]                                   # (n,T,d)
        Wje = self.Wj * self.Mj[:, None, :]
        Whe = self.Wh * self.Mh
        H = np.zeros((T + 1, n, self.h))                 # H[t+1] = state after step t, H[0] = zeros
        for t in range(T):
            z = Eg[:, t] @ self.W0 + self.b
            for j in range(1, self.K + 1):
                if t - j >= 0 and self.Mj[j - 1].any():
                    z = z + Eg[:, t - j] @ Wje[j - 1]
            if self.Mh.any():
                z = z + H[t] @ Whe
            H[t + 1] = np.tanh(z)
        return Eg, H, Wje, Whe

    def logits_all(self, S):
        Eg, H, _, _ = self.forward(S)
        return H[1:] @ self.Wo + self.bo                  # (T,n,C)

    def predict_last(self, S):
        lg = self.logits_all(S)
        ln = lengths(S)
        out = lg[ln - 2, np.arange(len(S))]
        return np.array(self.classes)[out.argmax(1)]

    def acc_last(self, S):
        return float((self.predict_last(S) == S_last(S)).mean())

    def step_cost(self):
        """multiply-adds per symbol read (without the output layer)."""
        return self.d * self.nact + self.d * self.Mj.sum() + self.Mh.sum()

    def sentence_cost(self, S, last_only):
        ln = lengths(S)
        reads = ln - 1                                    # symbols read (all but the last symbol, which is only predicted)
        outs = np.ones(len(S)) if last_only else reads
        if last_only and not self.Mh.any():
            reads = np.ones(len(S))                       # no hidden memory: only the step that gives the answer needs computing
        return float((reads * self.step_cost() + outs * self.nact * len(self.classes)).sum())

    def train(self, S, max_steps, lr=0.02, last_only=False, stop="last", wd=0.0, check=10, train=None, emask=None,
              shuffle_targets=None, hook=None, keep_going=False, persist=False):
        """Full-batch Adam on the loss summed over predicted positions, divided by the number of sentences.
        stop: 'last' = stop when the last symbol of every sentence is right; 'det' = when every determined position
        (given by self.det) is right as well; None = never stop early.  Returns the step at which the criterion was
        first met (checked every `check` steps), else None."""
        n, L = S.shape
        T = L - 1
        ln = lengths(S)
        Y = S[:, 1:]
        valid = Y != PAD
        if last_only:
            valid = np.zeros_like(valid)
            valid[np.arange(n), ln - 2] = True
        yc = np.where(valid, self.cmap[np.where(Y == PAD, 0, Y)], 0)
        assert (self.cmap[Y[valid]] >= 0).all(), "target outside classes"
        names = [p for p in self.NAMES if train is None or p in train]
        if persist and self._adam is not None:
            m, v, t0 = self._adam
        else:
            m = {p: np.zeros_like(getattr(self, p)) for p in self.NAMES}
            v = {p: np.zeros_like(getattr(self, p)) for p in self.NAMES}
            t0 = 0
        C = len(self.classes)
        done = None
        Ymask = valid.T                                   # (T,n)
        Yoh_idx = yc.T
        cost = self.sentence_cost(S, last_only)
        for t_loc in range(1, max_steps + 1):
            t_ = t0 + t_loc
            Eg, H, Wje, Whe = self.forward(S)
            lg = H[1:] @ self.Wo + self.bo                # (T,n,C)
            lg = lg - lg.max(2, keepdims=True)
            P = np.exp(lg)
            P /= P.sum(2, keepdims=True)
            dl = P.copy()
            ti, ni = np.nonzero(Ymask)
            dl[ti, ni, Yoh_idx[ti, ni]] -= 1.0
            dl *= Ymask[:, :, None] / n
            g = {"Wo": np.einsum("tnh,tnc->hc", H[1:], dl), "bo": dl.sum((0, 1))}
            dH_ = dl @ self.Wo.T                          # (T,n,h) direct
            gW0 = np.zeros_like(self.W0)
            gWj = np.zeros_like(self.Wj)
            gWh = np.zeros_like(self.Wh)
            gb = np.zeros_like(self.b)
            gEg = np.zeros_like(Eg)
            dz_next = None
            for t in range(T - 1, -1, -1):
                dh = dH_[t]
                if dz_next is not None and self.Mh.any():
                    dh = dh + dz_next @ Whe.T
                dz = dh * (1 - H[t + 1] ** 2)
                gb += dz.sum(0)
                gW0 += Eg[:, t].T @ dz
                gEg[:, t] += dz @ self.W0.T
                for j in range(1, self.K + 1):
                    if t - j >= 0 and self.Mj[j - 1].any():
                        gWj[j - 1] += (Eg[:, t - j].T @ dz) * self.Mj[j - 1][None, :]
                        gEg[:, t - j] += dz @ Wje[j - 1].T
                if self.Mh.any() and t >= 1:
                    gWh += (H[t].T @ dz) * self.Mh
                dz_next = dz
            gE = np.zeros_like(self.E)
            np.add.at(gE, S[:, :-1], gEg)
            gE[PAD] = 0
            if emask is not None:
                gE = gE * emask[:, None]
            g.update({"W0": gW0 + wd * self.W0, "Wj": gWj + wd * self.Wj * self.Mj[:, None, :], "Wh": gWh + wd * self.Wh * self.Mh,
                      "b": gb, "E": gE + wd * self.E})
            self.compute += 3.0 * cost
            self.steps += 1
            for p in names:
                m[p] = 0.9 * m[p] + 0.1 * g[p]
                v[p] = 0.999 * v[p] + 0.001 * g[p] ** 2
                setattr(self, p, getattr(self, p) - lr * (m[p] / (1 - 0.9 ** t_)) / (np.sqrt(v[p] / (1 - 0.999 ** t_)) + 1e-8))
            if persist:
                self._adam = (m, v, t_)
            if hook is not None:
                hook(self, t_)
            if t_loc % check == 0:
                self.compute += cost
                ok = self.acc_last(S) >= 1.0 if stop == "last" else (self.mastered_det(S) if stop == "det" else False)
                if done is None and ok:
                    done = t_loc
                    self.done_compute = self.compute
                    if stop and not keep_going:
                        return done
        return done

    def loss_last(self, S):
        lg = self.logits_all(S)
        ln = lengths(S)
        z = lg[ln - 2, np.arange(len(S))]
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return float(-lp[np.arange(len(S)), self.cmap[S_last(S)]].mean())

    # ---- per-position diagnostics
    def loss_by_position(self, S):
        lg = self.logits_all(S)
        lg = lg - lg.max(2, keepdims=True)
        lp = lg - np.log(np.exp(lg).sum(2, keepdims=True))
        n, L = S.shape
        T = L - 1
        Y = S[:, 1:]
        out = np.zeros(T)
        cnt = np.zeros(T)
        for t in range(T):
            ok = Y[:, t] != PAD
            c = self.cmap[Y[ok, t]]
            if (c < 0).any():
                out[t] = np.inf
            else:
                out[t] = -lp[t][np.nonzero(ok)[0], c].sum()
            cnt[t] = ok.sum()
        return out / np.maximum(cnt, 1), cnt

    def correct_matrix(self, S):
        lg = self.logits_all(S)
        pred = np.array(self.classes)[lg.argmax(2)].T      # (n,T)
        return pred == S[:, 1:]

    def mastered_det(self, S):
        if not hasattr(self, "_det_cache") or self._det_cache[0] is not S:
            _, det, _ = entropy_table(S)
            self._det_cache = (S, det)
        det = self._det_cache[1]
        return bool(self.correct_matrix(S)[det].all())


def fixed_net_cost_note():
    return "the round-seven fixed-position network is lang.Net in growing_networks/work/arith_language/lang.py"
