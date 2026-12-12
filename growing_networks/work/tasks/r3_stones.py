"""Round three, `tasks`, step 4: the smallest task where the network must act more than once.

THE GAME ("stones"). A pile of n stones, 1 <= n <= 12. Two players, the agent and the opponent, take turns; each turn
removes 1 or 2 stones (1 only when one stone is left). Whoever removes the last stone wins. The agent moves first
from a start pile s. The opponent plays perfectly when it can (it leaves a multiple of three if it can, takes all
if it can) and picks 1 or 2 with equal chance when every move loses.
Why it is the smallest of its kind: from s with s mod 3 = 0 the agent loses against this opponent whatever it does; from
every other s it wins exactly when it takes (n mod 3) stones at EVERY one of its turns, so a game from s = 10 has up to
four decisions and an early wrong move cannot be repaired later. The reward is only seen at the end (+1 win, -1 lose):
the agent is not told which move was wrong.
EXACT YARDSTICK. For a deterministic policy the chance of winning from each start is computed exactly by dynamic
programming (win_probability). Mastery = win chance 1 from every start with s mod 3 != 0 (equivalently: the move
n mod 3 at every pile n in 1..12 with n mod 3 != 0; the move at n = 1 is forced). No sampling in the score.
LEARNING. The network is shown the pile and answers with its move; it is trained by REINFORCE from the game result
only (batch of B games, starts uniform on 1..12, moves sampled from the network's own probabilities, advantage =
result minus the running average result). Adam. One hidden layer of H tanh nodes plus direct input->answer connections.
HOW THE PILE (STATE) IS SHOWN: onehot (12 nodes, one per pile size), magnitude (one node 2n/12-1), binary (4 digits +-1).
HOW THE MOVE (ACTION) IS SHOWN: 'nodes' (two answer nodes, softmax: one per move) or 'number' (one answer node: its sigmoid
is the chance of taking 2, i.e. the move is a quantity).
WORK: every decision the network makes while learning is one question = one use of every connection; every mastery check
(12 piles) is 12 questions and is counted too.
"""
from __future__ import annotations

import numpy as np

N = 12


def enc_pile(n, rep):
    if rep == "onehot":
        r = np.zeros(N); r[n - 1] = 1.0; return r
    if rep == "magnitude":
        return np.array([2.0 * n / N - 1.0])
    return np.array([1.0 if (n >> k) & 1 else -1.0 for k in range(4)])


def pile_table(rep):
    return np.array([enc_pile(n, rep) for n in range(1, N + 1)])


def win_probability(move):
    """move[n] in {1,2} for n in 1..N (move[1] is forced to 1). Exact chance to win from each start, agent first."""
    W = {0: 0.0}
    for n in range(1, N + 1):
        a = move[n] if n >= 2 else 1
        m = n - a
        if m == 0:
            W[n] = 1.0
        elif m % 3 != 0 or m <= 2:
            W[n] = 0.0
        else:
            W[n] = 0.5 * W[m - 1] + 0.5 * W[m - 2]
    return W


def mastered(move):
    W = win_probability(move)
    return all(W[n] == 1.0 for n in range(1, N + 1) if n % 3 != 0)


class Policy:
    def __init__(self, rep, action, hidden, rng):
        self.rep, self.action, self.H = rep, action, hidden
        self.tab = pile_table(rep)
        nin = self.tab.shape[1]
        self.nout = 2 if action == "nodes" else 1
        self.W = dict(ih=rng.normal(0, 0.5, (nin, hidden)), bh=np.zeros(hidden),
                      ho=rng.normal(0, 0.1, (hidden, self.nout)), io=rng.normal(0, 0.1, (nin, self.nout)),
                      bo=np.zeros(self.nout))
        self.m = {k: np.zeros_like(v) for k, v in self.W.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.W.items()}
        self.t = 0

    def n_conn(self):
        nin = self.tab.shape[1]
        return nin * self.H + self.H * self.nout + nin * self.nout

    def fwd(self, X):
        Hh = np.tanh(X @ self.W["ih"] + self.W["bh"])
        return Hh, Hh @ self.W["ho"] + X @ self.W["io"] + self.W["bo"]

    def prob_take2(self, X):
        _, z = self.fwd(X)
        if self.action == "nodes":
            z = z - z.max(1, keepdims=True)
            e = np.exp(z)
            return e[:, 1] / e.sum(1)
        return 1 / (1 + np.exp(-z[:, 0]))

    def greedy(self):
        p = self.prob_take2(self.tab)
        return {n: (2 if (p[n - 1] > 0.5 and n >= 2) else 1) for n in range(1, N + 1)}

    def update(self, X, a2, adv, rate):
        """ascent on sum adv * log pi(a); X rows are decisions, a2 true when move 2 was chosen"""
        Hh, z = self.fwd(X)
        if self.action == "nodes":
            zz = z - z.max(1, keepdims=True)
            e = np.exp(zz); p = e / e.sum(1, keepdims=True)
            onehot = np.stack([~a2, a2], 1).astype(float)
            dz = (onehot - p) * adv[:, None]
        else:
            p = 1 / (1 + np.exp(-z[:, 0]))
            dz = ((a2.astype(float) - p) * adv)[:, None]
        n = len(X)
        g = dict(io=-(X.T @ dz) / n, bo=-dz.sum(0) / n, ho=-(Hh.T @ dz) / n)
        dh = (dz @ self.W["ho"].T) * (1 - Hh ** 2)
        g["ih"] = -(X.T @ dh) / n
        g["bh"] = -dh.sum(0) / n
        self.t += 1
        for k in self.W:
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            self.W[k] -= rate * (self.m[k] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8)


def play_batch(pol, starts, rng):
    """returns decisions (pile numbers, took2 flags, episode ids) and results (+1/-1 per episode)"""
    n = np.array(starts)
    E = len(n)
    alive = np.ones(E, bool)
    res = np.zeros(E)
    dp, da, de = [], [], []
    while alive.any():
        idx = np.where(alive)[0]
        piles = n[idx]
        p2 = pol.prob_take2(pol.tab[piles - 1])
        a2 = (rng.random(len(idx)) < p2) & (piles >= 2)
        dec = piles >= 2
        dp.append(piles[dec]); da.append(a2[dec]); de.append(idx[dec])
        n[idx] = piles - np.where(a2, 2, 1)
        won = n[idx] == 0
        res[idx[won]] = 1.0
        alive[idx[won]] = False
        idx2 = np.where(alive)[0]
        m = n[idx2]
        # opponent
        take = np.where((m % 3 != 0), m % 3, rng.integers(1, 3, len(m)))
        take = np.where(m <= 2, m, take)
        n[idx2] = m - take
        lost = n[idx2] == 0
        res[idx2[lost]] = -1.0
        alive[idx2[lost]] = False
    return np.concatenate(dp), np.concatenate(da), np.concatenate(de), res


def learn(rep, action, hidden, seed, rate=0.02, batch=64, max_updates=4000, check_every=20, adv_scale=1.0):
    rng = np.random.default_rng(seed)
    pol = Policy(rep, action, hidden, rng)
    base = 0.0
    work = 0.0
    for u in range(1, max_updates + 1):
        # mastery check (counted)
        if u % check_every == 1:
            work += N * pol.n_conn()
            if mastered(pol.greedy()):
                return dict(mastered=True, updates=u - 1, work=work, conn=pol.n_conn(), games=(u - 1) * batch)
        starts = rng.integers(1, N + 1, batch)
        piles, a2, ep, res = play_batch(pol, starts, rng)
        work += len(piles) * pol.n_conn()
        base = 0.9 * base + 0.1 * res.mean() if u > 1 else res.mean()
        adv = (res[ep] - base) * adv_scale
        pol.update(pol.tab[piles - 1], a2, adv, rate)
    work += N * pol.n_conn()
    return dict(mastered=mastered(pol.greedy()), updates=max_updates, work=work, conn=pol.n_conn(), games=max_updates * batch)


if __name__ == "__main__":
    import sys, time
    for rep in ("onehot", "magnitude", "binary"):
        for action in ("nodes", "number"):
            t = time.time()
            rs = [learn(rep, action, 8, s) for s in (100, 101)]
            print(rep, action, [(r["mastered"], r["updates"], "%.1e" % r["work"]) for r in rs], round(time.time() - t, 1), flush=True)
