"""Library of the `lookahead` agent (round thirteen, 20261216): networks, teacher-labelled data,
training and play for Connect Four without search at play time.

Teacher = depth-limited search program (c4lib.move_scores_depth). It is used ONLY to make
training targets and to score; the network that plays looks once (argmax of its move output).
Declared outside hand: the teacher program (the rules of the game are also supplied by the code).
"""
import sys, os, time, random, json
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import c4lib

torch.set_num_threads(1)
torch.set_flush_denormal(True)
H1, HEIGHT, WIDTH = 7, 6, 7
# bit index of cell (row_from_top r, col c)
_BITS = np.array([[1 << (c * H1 + (HEIGHT - 1 - r)) for c in range(WIDTH)] for r in range(HEIGHT)], dtype=np.uint64)


def obs_batch(pos, mask):
    """pos, mask: arrays of uint64 -> float32 (n, 2, 6, 7)."""
    pos = np.asarray(pos, dtype=np.uint64); mask = np.asarray(mask, dtype=np.uint64)
    opp = pos ^ mask
    a = ((pos[:, None, None] & _BITS[None]) != 0).astype(np.float32)
    b = ((opp[:, None, None] & _BITS[None]) != 0).astype(np.float32)
    return np.stack([a, b], axis=1)


def child_obs_batch(pos, mask):
    """For each of 7 columns, the observation of the child position (seen by the next mover) and a
    legality flag and a 'this move wins' flag. Returns (n,7,2,6,7), (n,7), (n,7)."""
    pos = np.asarray(pos, dtype=np.uint64); mask = np.asarray(mask, dtype=np.uint64)
    n = len(pos)
    outs = np.zeros((n, 7, 2, HEIGHT, WIDTH), dtype=np.float32)
    legal = np.zeros((n, 7), dtype=np.float32); wins = np.zeros((n, 7), dtype=np.float32)
    for c in range(7):
        top = (mask >> np.uint64(HEIGHT - 1 + c * H1)) & np.uint64(1)
        ok = top == 0
        newmask = mask | (mask + np.uint64(1 << (c * H1)))
        stone = newmask ^ mask
        mover_after = pos | stone
        cp = np.where(ok, pos ^ mask, 0).astype(np.uint64)
        cm = np.where(ok, newmask, 0).astype(np.uint64)
        outs[:, c] = obs_batch(cp, cm)
        legal[:, c] = ok
        for i in np.nonzero(ok)[0]:
            wins[i, c] = c4lib.is_win(int(pos[i]), int(mask[i]), c)
    return outs, legal, wins


class Net(nn.Module):
    """The champion's design with adjustable sizes: three 3x3 convolutions (ch channels, batch norm,
    ReLU), then a policy branch and a value branch of `hid` neurons each. Optional world-model head:
    predicts, for each of the 7 columns, the board after the move (2 planes of 42 cells) and whether
    the move wins."""

    def __init__(self, ch=64, hid=128, worldmodel=False, wm_hid=256):
        super().__init__()
        self.ch, self.hid = ch, hid
        self.trunk = nn.Sequential(
            nn.Conv2d(2, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU())
        feat = ch * 42
        self.policy_fc = nn.Linear(feat, hid); self.policy_out = nn.Linear(hid, 7)
        self.value_fc = nn.Linear(feat, hid); self.value_out = nn.Linear(hid, 1)
        self.wm = None
        if worldmodel:
            self.wm = nn.Sequential(nn.Linear(feat, wm_hid), nn.ReLU(), nn.Linear(wm_hid, 7 * 84 + 7))

    def forward(self, x, wm=False):
        f = torch.flatten(self.trunk(x), 1)
        p = self.policy_out(torch.relu(self.policy_fc(f)))
        v = torch.tanh(self.value_out(torch.relu(self.value_fc(f)))).squeeze(-1)
        if wm:
            return p, v, self.wm(f)
        return p, v

    def n_weights(self):
        return sum(p.numel() for p in self.parameters())


def champion_net():
    from harness.improvement_loop import Store
    m, _ = Store("/local/home/cmcol/projects/adaptive-intelligence/store").archive.load_policy("connect4-L5-pol-00190")
    net = Net(64, 128)
    net.load_state_dict({k: v for k, v in m.state_dict().items()}, strict=False)
    net.eval()
    return net


@torch.no_grad()
def policy_scores(net, pos, mask, bs=2048):
    net.eval()
    out = []
    for i in range(0, len(pos), bs):
        x = torch.from_numpy(obs_batch(pos[i:i + bs], mask[i:i + bs]))
        out.append(net(x)[0].numpy())
    return np.concatenate(out) if out else np.zeros((0, 7))


def legal_mask_arr(mask):
    mask = np.asarray(mask, dtype=np.uint64)
    return np.stack([((mask >> np.uint64(HEIGHT - 1 + c * H1)) & np.uint64(1)) == 0 for c in range(7)], axis=1)


def net_move(net, pos, mask):
    q = policy_scores(net, np.array([pos], dtype=np.uint64), np.array([mask], dtype=np.uint64))[0]
    lg = c4lib.legal(mask)
    return max(lg, key=lambda c: q[c])


def teacher_row(pos, mask, plies, depth):
    ms = c4lib.move_scores_depth(pos, mask, plies, depth)
    s = np.full(7, np.nan, dtype=np.float32)
    for c, v in ms.items():
        s[c] = v
    return s


def q_of(scores):
    """Map teacher scores to a bounded value per move: forced results (|s| >= 50) become +-100,
    guesses beyond the horizon stay as they are (-49..49)."""
    q = np.where(np.abs(scores) >= 50, np.sign(scores) * 100.0, scores)
    return q


def make_positions(chooser, n, seed, minply=2, maxply=36, eps=0.2, take=0.5, opening=(2, 3), ban=()):
    """Play games where each move is random with probability eps (or always, if chooser is None)
    and otherwise chosen by chooser(pos, mask); return up to n distinct (pos, mask, plies).
    Games whose first `opening` moves equal a tuple in `ban` are not used (keeps the evaluation
    openings out of the training data)."""
    rng = random.Random(seed)
    ban = set(tuple(b) for b in ban)
    seen = set(); out = []
    while len(out) < n:
        pos = mask = 0; plies = 0
        k = rng.randint(*opening)
        first = []
        while True:
            lg = c4lib.legal(mask)
            if not lg: break
            if plies < k or chooser is None or rng.random() < eps:
                c = rng.choice(lg)
            else:
                c = chooser(pos, mask)
            if c4lib.is_win(pos, mask, c): break
            first.append(c)
            if plies + 1 == k and tuple(first) in ban:
                break
            pos, mask = c4lib.play(pos, mask, c); plies += 1
            if minply <= plies <= maxply and rng.random() < take and (pos, mask) not in seen:
                seen.add((pos, mask)); out.append((pos, mask, plies))
                if len(out) >= n: break
    return out


def label(positions, depth):
    P = np.array([p[0] for p in positions], dtype=np.uint64)
    M = np.array([p[1] for p in positions], dtype=np.uint64)
    PL = np.array([p[2] for p in positions], dtype=np.int32)
    S = np.stack([teacher_row(int(p), int(m), int(pl), depth) for p, m, pl in zip(P, M, PL)]) if len(P) else np.zeros((0, 7), np.float32)
    return {"pos": P, "mask": M, "plies": PL, "scores": S}


def cat(ds):
    return {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}


def save_ds(d, path):
    np.savez_compressed(path, **d)


def load_ds(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def mirror_ds(d):
    """Left-right mirror of positions and scores (the game is symmetric)."""
    def flip_bits(x):
        x = int(x); r = 0
        for c in range(7):
            col = (x >> (c * H1)) & ((1 << H1) - 1)
            r |= col << ((6 - c) * H1)
        return r
    P = np.array([flip_bits(x) for x in d["pos"]], dtype=np.uint64)
    M = np.array([flip_bits(x) for x in d["mask"]], dtype=np.uint64)
    return {"pos": P, "mask": M, "plies": d["plies"], "scores": d["scores"][:, ::-1].copy()}


def targets(d, tau=10.0):
    S = d["scores"]
    legal = ~np.isnan(S)
    q = q_of(np.where(legal, S, 0.0))
    z = np.where(legal, q / tau, -1e9)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z) * legal
    pt = e / e.sum(1, keepdims=True)
    vt = np.where(legal, q, -1e9).max(1) / 100.0
    return pt.astype(np.float32), vt.astype(np.float32), legal


def train(net, d, epochs=10, lr=1e-3, bs=256, seed=0, wm_weight=0.0, wd=0.0, log=None, weights_value=0.5, eval_fn=None, tg=None):
    """Distil teacher targets into the network. d must contain pos, mask, scores (augment with mirror
    before calling if wanted). Returns the list of per-epoch logs."""
    g = torch.Generator().manual_seed(seed)
    rng = np.random.RandomState(seed)
    pt, vt, legal = tg if tg is not None else targets(d)
    X = torch.from_numpy(obs_batch(d["pos"], d["mask"]))
    PT = torch.from_numpy(pt); VT = torch.from_numpy(vt); LG = torch.from_numpy(legal)
    if wm_weight > 0:
        co, cl, cw = child_obs_batch(d["pos"], d["mask"])
        CO = torch.from_numpy(co.reshape(len(co), 7, 84)); CL = torch.from_numpy(cl); CW = torch.from_numpy(cw)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    n = len(X); steps = epochs * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    hist = []
    for ep in range(epochs):
        net.train()
        perm = torch.from_numpy(rng.permutation(n))
        tl = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2: continue
            out = net(X[idx], wm=wm_weight > 0)
            logits = out[0].masked_fill(~LG[idx], -1e9)
            lp = F.log_softmax(logits, 1)
            loss = -(PT[idx] * lp).masked_fill(~LG[idx], 0).sum(1).mean() + weights_value * F.mse_loss(out[1], VT[idx])
            if wm_weight > 0:
                w = out[2]
                pred = w[:, :588].reshape(-1, 7, 84); predw = w[:, 588:]
                m = CL[idx].unsqueeze(-1)
                bce = F.binary_cross_entropy_with_logits(pred, CO[idx], reduction="none") * m
                loss = loss + wm_weight * (bce.sum() / (m.sum() * 84 + 1e-9)
                                           + (F.binary_cross_entropy_with_logits(predw, CW[idx], reduction="none") * CL[idx]).sum() / (CL[idx].sum() + 1e-9))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tl += float(loss) * len(idx)
        rec = {"epoch": ep, "loss": tl / n}
        if eval_fn is not None:
            rec.update(eval_fn(net))
        hist.append(rec)
        if log: print(json.dumps(rec), file=log, flush=True)
    net.eval()
    return hist


def agreement(net, d):
    """Held-out measures against teacher labels in d (the net looks once):
    top1 = share where the net's move has teacher score within 0 of the best (ties allowed, forced
    wins/losses compared as +-100); win_found = share of positions with a forced win in the teacher's
    horizon where the net picks a forced-winning move; loss_avoided = share of positions where some
    move is not a forced loss and the net picks a non-losing move; top1_vs_random = same for a
    uniformly random legal move (the chance level)."""
    S = d["scores"]
    legal = ~np.isnan(S)
    q = np.where(legal, q_of(np.where(legal, S, 0.0)), -1e9)
    lg = policy_scores(net, d["pos"], d["mask"])
    lg = np.where(legal, lg, -1e9)
    pick = lg.argmax(1)
    idx = np.arange(len(S))
    best = q.max(1)
    ok = q[idx, pick] >= best - 1e-6
    chance = ((q >= best[:, None] - 1e-6) & legal).sum(1) / legal.sum(1)
    hasw = best >= 100
    notl = ((q > -100) & legal).any(1)
    return {"top1": float(ok.mean()), "chance_top1": float(chance.mean()),
            "win_found": float((q[idx, pick][hasw] >= 100).mean()) if hasw.any() else None,
            "n_win_pos": int(hasw.sum()),
            "loss_avoided": float((q[idx, pick][notl] > -100).mean()) if notl.any() else None,
            "n": int(len(S))}


def play_vs_c(net, depth, openings, think_depth=None):
    """The net (one look) against the C depth-limited program looking `depth` plies; both seats for
    every opening. Returns wins, draws, losses of the net. The program breaks ties centre-first."""
    w = d = l = 0
    for first in (True, False):
        for op in openings:
            pos = mask = 0; plies = 0; res = None
            net_turn = first
            alive = True
            for c in op:
                if c4lib.is_win(pos, mask, c): alive = False; break
                pos, mask = c4lib.play(pos, mask, c); plies += 1
            # after the opening, side to move alternates; the opening has len(op) moves
            net_turn = first if len(op) % 2 == 0 else (not first)
            # convention of the harness: policy_is_p1 means the net moves first in the whole game, so it
            # moves at even plies; compute from parity
            net_turn = ((plies % 2 == 0) == first)
            while alive:
                lg = c4lib.legal(mask)
                if not lg: res = 0.5; break
                if net_turn:
                    c = net_move(net, pos, mask)
                else:
                    ms = c4lib.move_scores_depth(pos, mask, plies, depth)
                    best = max(ms[c] for c in lg)
                    c = next(x for x in (3, 2, 4, 1, 5, 0, 6) if x in ms and ms[x] == best)
                if c4lib.is_win(pos, mask, c):
                    res = 1.0 if net_turn else 0.0; break
                pos, mask = c4lib.play(pos, mask, c); plies += 1
                net_turn = not net_turn
            if res is None: res = 0.5
            w += res == 1.0; d += res == 0.5; l += res == 0.0
    return int(w), int(d), int(l)


def openings():
    from harness.tasks.connect4_ladder_v2 import FreshOpeningsLadderBenchmark
    b = FreshOpeningsLadderBenchmark()
    return [list(o) for o in b.standard], [list(o) for o in b.fresh]


def share(wdl):
    w, d, l = wdl
    return (w + 0.5 * d) / (w + d + l)
