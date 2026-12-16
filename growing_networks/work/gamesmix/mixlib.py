"""Round twelve, `games`: parts-of-the-game tasks, the two-arm test on four in a row, and a
self-paced learner over several games. Imports (does not change) the round-ten transfer code.

The network is the transfer Net (three 3x3 convolutions, mean and max over cells, hidden layer h1,
value output h2) plus one extra output layer `aux` (2 outputs) used only for the part tasks.
"""
from __future__ import annotations
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.dont_write_bytecode = True
TRANSFER = "/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/transfer"
sys.path.insert(0, TRANSFER)
import tlib  # noqa: E402
import tnet  # noqa: E402
from tlib import game, yard, Learner  # noqa: E402

torch.set_num_threads(1)


class MixNet(tlib.Net):
    def __init__(self, C=16, H=32):
        super().__init__(C, H)
        self.aux = nn.Linear(H, 2)

    def features(self, x):
        x = F.relu(self.c3(F.relu(self.c2(F.relu(self.c1(x))))))
        return F.relu(self.h1(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)))

    def aux_logits(self, g, boards, mover):
        x = tnet.encode(boards, mover, "rel")
        x = x.reshape(x.shape[0], 2, g.rows, g.cols)
        return self.aux(self.features(x))


# ---------------------------------------------------------------------------------------------
# The part tasks (exact, solved answers). A question is a board and the player who just moved.
#   part 1: "is there a line of four on this board for the player who just moved?"
#   part 2: "can the player to move next make four with one move?"
# "Which move makes four" is part 1 asked of the board after each move; "which move stops the other
# player making four" is part 2 asked of the board after each move (choose the move that gives "no").
# ---------------------------------------------------------------------------------------------
def random_positions(g, n, rng):
    """n reachable positions of game g from random play (many games in parallel), and the player who just moved."""
    out_b, out_m = [], []
    have = 0
    while have < n:
        G = 500
        boards = np.zeros((G, g.n), np.int8)
        alive = np.ones(G, bool)
        p = 1
        for ply in range(g.n):
            idx = np.nonzero(alive)[0]
            if len(idx) == 0:
                break
            A, cells = g.after_all(boards[idx], p)
            legal = cells >= 0
            r = (rng.rand(*legal.shape) + 0.01) * legal
            pick = r.argmax(1)
            ch = A[np.arange(len(idx)), pick]
            boards[idx] = ch
            out_b.append(ch.copy())
            out_m.append(np.full(len(idx), p, np.int8))
            have += len(idx)
            ended = g.wins(ch, p) | (ply + 1 == g.n)
            alive[idx[ended]] = False
            p = 3 - p
    allb, allm = np.concatenate(out_b), np.concatenate(out_m)
    sel = rng.permutation(len(allb))[:n]
    return allb[sel], allm[sel]


def part_labels(g, boards, mover):
    mover = np.asarray(mover)
    four = g.wins(boards, mover[:, None, None])
    can = np.zeros(len(boards), bool)
    for p in (1, 2):
        idx = np.nonzero((mover != p) & ~four)[0]          # player p is to move next
        if len(idx) == 0:
            continue
        A, cells = g.after_all(boards[idx], p)
        w = g.wins(A, p) & (cells >= 0)
        can[idx] = w.any(1)
    return four.astype(np.float32), can.astype(np.float32)


def part_set(g, n, seed):
    """n questions, balanced: about half of each part's answers are 'yes'. Returns boards, mover, labels (n,2)."""
    rng = np.random.RandomState(seed)
    B, M, Y = [], [], []
    need = [n // 2, n // 2]
    pool = 0
    while True:
        b, m = random_positions(g, 4000, rng)
        f, c = part_labels(g, b, m)
        for i in range(len(b)):
            y = (f[i], c[i])
            B.append(b[i]); M.append(m[i]); Y.append(y)
        pool += len(b)
        Yn = np.array(Y)
        if (Yn[:, 0] == 1).sum() >= need[0] and (Yn[:, 1] == 1).sum() >= need[1] and pool >= 4 * n:
            break
    B, M, Y = np.array(B), np.array(M), np.array(Y, np.float32)
    # keep every 'yes' for either part up to n/2 each, fill with 'no' rows
    yes = np.nonzero((Y[:, 0] == 1) | (Y[:, 1] == 1))[0]
    no = np.nonzero((Y[:, 0] == 0) & (Y[:, 1] == 0))[0]
    rng.shuffle(yes); rng.shuffle(no)
    k = n // 2
    idx = np.concatenate([yes[:k], no[:n - k]])
    rng.shuffle(idx)
    return B[idx], M[idx], Y[idx]


def part_accuracy(net, g, B, M, Y):
    with torch.no_grad():
        lg = net.aux_logits(g, B, torch.as_tensor(M))
    pred = (lg > 0).float().numpy()
    return (pred == Y).mean(0)  # per part


def move_picking(net, g, B, M, Y):
    """Share of positions with at least one move-making-four (or one move that stops the opponent's four)
    where the net's choice (using only the part outputs) is right. Uses the boards before the move:
    B is a position with player to move = 3-M."""
    ok_make, n_make, ok_stop, n_stop = 0, 0, 0, 0
    for i in range(len(B)):
        if Y[i, 0] == 1:
            continue
        p = int(3 - M[i])
        cells = g.move_cells(B[i][None])[0]
        legal = np.nonzero(cells >= 0)[0]
        if len(legal) == 0:
            continue
        A = np.repeat(B[i][None], len(legal), 0)
        for j, s in enumerate(legal):
            A[j, cells[s]] = p
        mv = np.full(len(legal), p)
        win_true = np.array([g.wins(a[None], p)[0] for a in A])
        with torch.no_grad():
            lg = net.aux_logits(g, A, torch.as_tensor(mv)).numpy()
        if win_true.any():
            n_make += 1
            ok_make += bool(win_true[int(lg[:, 0].argmax())])
        # stopping: the opponent (3-p) may win next from the board after my move
        _, opp_can = part_labels(g, A, mv)
        if opp_can.any() and not opp_can.all():
            n_stop += 1
            ok_stop += not opp_can[int(lg[:, 1].argmin())]
    return (ok_make / max(n_make, 1), n_make, ok_stop / max(n_stop, 1), n_stop)


def train_parts(net, g, train, test, seed, coin=False, max_questions=400000, target=0.995, batch=64, lr=2e-3,
                check_every=64):
    """Teach the two part tasks until both are answered right on at least `target` of held-back questions
    and of a training sample. coin=True: the answers are replaced by fresh coin flips at every showing
    (control; the network is thrown away afterwards). Returns the number of exposures
    (one exposure = one showing of one question for one part) and the held-back accuracy."""
    B, M, Y = train
    rng = np.random.RandomState(seed)
    opt = torch.optim.Adam([p for p in net.parameters()], lr=lr)
    shown = 0
    t0 = time.time()
    curve = []
    best = None
    while shown < max_questions:
        for _ in range(check_every):
            idx = rng.randint(0, len(B), batch)
            y = torch.as_tensor(Y[idx])
            if coin:
                y = torch.as_tensor(rng.randint(0, 2, y.shape).astype(np.float32))
            lg = net.aux_logits(g, B[idx], torch.as_tensor(M[idx]))
            loss = F.binary_cross_entropy_with_logits(lg, y)
            opt.zero_grad(); loss.backward(); opt.step()
            shown += batch * 2
        ho = part_accuracy(net, g, *test)
        tr = part_accuracy(net, g, B[:3000], M[:3000], Y[:3000])
        curve.append((shown, float(ho.min()), float(tr.min())))
        if not coin and ho.min() >= target and tr.min() >= target:
            break
    return dict(exposures=shown, heldback=[float(x) for x in part_accuracy(net, g, *test)],
                train=[float(x) for x in part_accuracy(net, g, B[:3000], M[:3000], Y[:3000])],
                seconds=round(time.time() - t0, 1), reached=bool(curve and curve[-1][1] >= target and curve[-1][2] >= target))


# ---------------------------------------------------------------------------------------------
def play2(L, max_games, stop_at=None, eval_every=10, decay_total=None):
    """Like tlib.play, but also records training rows (exposures) at each evaluation and
    returns the games and exposures at which each set score was first reached."""
    thr = (0.80, 0.90, 0.95)
    cross, curve = {}, []
    g0, r0, w0 = L.games, L.rows_train, L.work
    total = decay_total or max_games
    while L.games - g0 < max_games:
        for _ in range(eval_every):
            L.selfplay_round()
        for gr in L.opt.param_groups:
            gr["lr"] = L.lr * max(0.05, 1 - (L.games - g0) / total)
        s = L.score(count=False)
        curve.append((L.games - g0, L.rows_train - r0, s))
        for t in thr:
            if s >= t and str(t) not in cross:
                cross[str(t)] = (L.games - g0, L.rows_train - r0, L.work - w0)
        if stop_at is not None and s >= stop_at:
            break
    return dict(cross=cross, curve=curve, games=L.games - g0, rows=L.rows_train - r0, work=L.work - w0,
                final=curve[-1][2])
