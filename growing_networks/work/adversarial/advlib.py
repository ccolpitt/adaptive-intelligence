"""Round thirteen, `adversarial`: a self-play learner with switchable rules for adversarial games.

Rules (each switch is off in the plain learner):
  eps_sched   function games -> exploration rate (share of moves played at random); plain = 0.7 always.
  endfirst    games start from positions with few empty cells (played at random); the number of empty cells allowed
              grows from 3 to all over the first `endfirst` games (learning from the end of the game backward).
  pool        in half of the games one seat is played by an older copy of the network (an opponent pool).
  opening     the first two plies of every game are random (opening variety).
  allowed_first  move slots the first player may open with (the others are "never trained openings").
All rules train on the same rows: every afterstate gets as target the exact result at the end of the game, or minus
the best value the other side then has (the plain learner's rule).
"""
import copy, sys
import numpy as np
import torch
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/gamesmix")
from mixlib import *  # noqa


class AdvLearner(Learner):
    def __init__(self, g, net, y, eps_sched=None, endfirst=0, pool=False, opening=False, allowed_first=None, **kw):
        super().__init__(g, net, y, **kw)
        self.eps_sched, self.endfirst, self.pool_on, self.opening = eps_sched, endfirst, pool, opening
        self.allowed_first = allowed_first
        self.pool = []
        self.rounds = 0

    def _slot_ok(self, legal, ply_arr):
        ok = legal.copy()
        if self.allowed_first is not None:
            first = ply_arr == 0
            if first.any():
                m = np.zeros(legal.shape[1], bool)
                m[self.allowed_first] = True
                ok[first] &= m[None, :]
        return ok

    def selfplay_round(self):
        g, net, B = self.g, self.net, self.B
        self.rounds += 1
        eps = self.eps_sched(self.games) if self.eps_sched else self.eps
        boards = np.zeros((B, g.n), np.int8)
        alive = np.ones(B, bool)
        pre = np.zeros(B, int)
        if self.endfirst:
            m_empty = min(g.n, 3 + int((g.n - 3) * min(1.0, self.games / self.endfirst)))
            pre = np.maximum(g.n - self.rng.randint(2, m_empty + 1, B), 0)
        elif self.opening:
            pre[:] = 2
        for ply in range(int(pre.max())):
            idx = np.nonzero(alive & (pre > ply))[0]
            if len(idx) == 0:
                continue
            p = 1 if ply % 2 == 0 else 2
            A, cells = g.after_all(boards[idx], p)
            legal = self._slot_ok(cells >= 0, np.full(len(idx), ply))
            r = (self.rng.rand(*legal.shape) + 0.01) * legal
            ch = A[np.arange(len(idx)), r.argmax(1)]
            boards[idx] = ch
            dead = g.wins(ch, p) | (ch != 0).all(1)
            alive[idx[dead]] = False
        nplaced = (boards != 0).sum(1)
        opp_seat = np.zeros(B, int)
        old = None
        if self.pool_on and self.pool:
            old = self.pool[self.rng.randint(len(self.pool))]
            opp_seat = np.where(self.rng.rand(B) < 0.5, self.rng.randint(1, 3, B), 0)
        prev_b = np.zeros((B, g.n), np.int8)
        prev_ok = np.zeros(B, bool)
        self.games += B
        for it in range(g.n):
            idx_all = np.nonzero(alive)[0]
            if len(idx_all) == 0:
                break
            xs, ts = [], []
            par = nplaced[idx_all] % 2 == 0
            for p in (1, 2):
                sel = idx_all[par == (p == 1)]
                if len(sel) == 0:
                    continue
                A, cells = g.after_all(boards[sel], p)
                legal = cells >= 0
                win = g.wins(A, p) & legal
                full = (nplaced[sel] + 1 == g.n)
                R = len(sel) * g.M
                with torch.no_grad():
                    V = net.value(g, A.reshape(R, g.n), p).reshape(len(sel), g.M).numpy()
                self._count(R)
                Vc = V
                if old is not None:
                    use = opp_seat[sel] == p
                    if use.any():
                        with torch.no_grad():
                            Vo = old.value(g, A[use].reshape(-1, g.n), p).reshape(-1, g.M).numpy()
                        Vc = V.copy()
                        Vc[use] = Vo
                        self._count(int(use.sum()) * g.M)
                Vm = np.where(legal, V, -9)
                okmask = self._slot_ok(legal, nplaced[sel])
                Vch = np.where(okmask, Vc, -9)
                has_prev = prev_ok[sel]
                if has_prev.any():
                    xs.append(prev_b[sel][has_prev])
                    ts.append(-Vm.max(1)[has_prev])
                term = legal & (win | full[:, None])
                if term.any():
                    b, m = np.nonzero(term)
                    xs.append(A[b, m])
                    ts.append(np.where(win[b, m], 1.0, 0.0))
                noisy = Vch + self.rng.rand(*Vch.shape) * 1e-6
                greedy = noisy.argmax(1)
                rnd = np.array([self.rng.choice(np.nonzero(l)[0]) for l in okmask])
                pick = np.where(self.rng.rand(len(sel)) < eps, rnd, greedy)
                ch = A[np.arange(len(sel)), pick]
                ended = win[np.arange(len(sel)), pick] | full
                boards[sel] = ch
                nplaced[sel] += 1
                prev_b[sel] = ch
                prev_ok[sel] = ~ended
                alive[sel[ended]] = False
            if xs:
                self.train_rows(np.concatenate(xs), np.concatenate(ts).astype(np.float32), None, it, 0)
        if self.pool_on and self.rounds % 20 == 0:
            self.pool.append(copy.deepcopy(net).eval())
            self.pool = self.pool[-6:]


def play_vs_perfect(net, g, sol, rng, first_slots=None, n_per=20, as_first=True):
    """The network (greedy) against the perfect player (random among best moves).
    Returns the net's points per game (win 1, draw 0.5, loss 0). first_slots: the first player's first move is
    forced to one of these slots (None = free); as_first: the network is the first player."""
    pts = []
    for _ in range(n_per):
        for slot0 in (first_slots if first_slots is not None else [None]):
            b = np.zeros(g.n, np.int8)
            p = 1
            res = 0.5
            for ply in range(g.n):
                cells = g.move_cells(b[None])[0]
                net_turn = (p == 1) == as_first
                if ply == 0 and slot0 is not None:
                    s = slot0
                elif net_turn:
                    A, _c = g.after_all(b[None], p)
                    with torch.no_grad():
                        v = net.value(g, A[0], p).numpy()
                    s = int(np.where(cells >= 0, v, -9).argmax())
                else:
                    _pp, mv = sol[bytes(b)]
                    best = max(mv.values())
                    s = int(rng.choice([k for k, x in mv.items() if x == best]))
                b[cells[s]] = p
                if g.wins(b[None], p)[0]:
                    res = 1.0 if net_turn else 0.0
                    break
                p = 3 - p
            pts.append(res)
    return float(np.mean(pts))
