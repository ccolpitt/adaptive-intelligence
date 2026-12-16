"""20261216 channels agent (round thirteen): the smallest set of output channels, and a network that chooses among them.

Channels (three, 11 answer neurons, plus 3 "answering here" neurons = 14 output neurons):
  number  1 neuron, linear.  Read: output x 5, rounded to a whole number.   (sums, counts, differences, positions)
  yesno   1 neuron, logit.   Read: above 0 means yes.
  act     9 neurons.         Read: the largest one is the slot chosen (left/right use slots 0 and 1; a cell of the
                             three-in-a-row board is one of slots 0 to 8).    (an action of mine: which one of several)
  here    3 neurons.         The channel whose neuron is largest is the channel the answer is read from.

Evaluator (arrays below): for each question it holds which channels are acceptable (exactly one, set by the kind of
true answer), the true number, the true yes/no, or the set of acceptable action slots. It marks a question right iff
the channel the network answered on is acceptable and the value read from it is true (or, for act, in the set of
acceptable slots). It never names the channel.

Arms (what differs is only how the `here` neurons and the value readouts are taught):
  right   Q4 scheme. A channel is sampled from softmax(here). Its readout is taught the true value if the channel is
          acceptable. here is taught by REINFORCE with reward 1 iff the answer on the sampled channel was right.
  form    as right, but the reward is 1 iff the sampled channel is acceptable (evaluator says only: right form or not).
  full    the evaluator marks every channel acceptable or not; here is taught by a sigmoid cross entropy on all three.
          (readout is taught on the sampled channel as in right.)
  fixed   CONTROL, outside hand: the program writes the true value on the acceptable channel for every question and
          teaches here toward it.
  onech   ABLATION: one number neuron for every kind of answer (yes = 1, no = 0, action slot = its index). No here.
  q4      the round-twelve scheme for comparison: four channels (number, ten fingers, yesno, 2 actions), 4 here.  [not run in the main set]
"""
from __future__ import annotations

import re
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "growing_networks" / "work" / "taskbank"))
sys.path.insert(0, str(ROOT / "growing_networks" / "work" / "transfer"))
import bank  # noqa: E402

NUM, YN, ACT, FING = 0, 1, 2, 3
CHN = ["number", "yesno", "act", "fingers"]
KF = 10
NSLOT = 9
NACT = 9
NUM_SCALE = 5.0
LEFT, RIGHT = 0, 1

TRAIN_BANK = [
    # yes-or-no (15)
    "and", "or", "different", "and_then_or", "parity3", "n_equal", "n_less", "n_plus_one_check", "majority3", "majority5",
    "exactly_two3", "within_one", "largest_is_first", "between", "diff_at_least_2",
    # whole numbers, never negative (14)
    "n_add", "n_max", "n_mul", "count4", "count5", "add3", "abs_diff", "max3", "rank_of_first", "plus_two", "minus_one",
    "rem3", "stones_move3", "mul_add",
    # whole numbers that can be negative (5)
    "n_sub", "n_compare", "sub3", "c_plus_minus", "push_speed",
]
UNTAUGHT_BANK = ["n_add_check", "add4", "max4", "count3", "sub_check", "equal3", "or3", "stones_win2", "mul3", "minus_two",
                 "same", "plus_three"]
ACTION = {
    "go_to_target": ([("pos", 0, 7), ("target", 0, 7)], lambda x: RIGHT if x[1] > x[0] else LEFT,
                     "A ball is at position a and a target at position b. Push left or right to move the ball toward the target?",
                     lambda x: x[0] != x[1]),
    "stay_inside": ([("pos", 0, 7)], lambda x: LEFT if x[0] >= 4 else RIGHT,
                    "A ball is at position a on a line of 8 positions. Push left or right toward the middle of the line?", None),
    "go_away": ([("pos", 0, 7), ("target", 0, 7)], lambda x: LEFT if x[1] > x[0] else RIGHT,
                "A ball is at position a and a danger at position b. Push left or right to move the ball away from the danger?",
                lambda x: x[0] != x[1]),
}
TRAIN_ACTION = ["go_to_target", "stay_inside"]
UNTAUGHT_ACTION = ["go_away"]
GAME = "ttt"
GAME_DOC = "Three in a row on a board of nine cells, you are the player to move. Which cell should you play?"
GAME_TRAIN, GAME_HOLD = 300, 150      # positions per run, taught and held back


class Item:
    __slots__ = ("task", "x", "kind", "num", "yn", "actmask")


def _tok(s):
    return re.findall(r"[a-z]+|[-+x*/=<>]|\d", s.lower())


_yard = None


def yard():
    global _yard
    if _yard is None:
        import games
        _yard = games.Yardstick(games.GAMES[GAME])
    return _yard


def task_questions(name):
    """-> (list of (input vector (NSLOT floats), kind, num, yn, actmask or None), doc)."""
    qs = []
    if name in ACTION:
        fields, rule, doc, valid = ACTION[name]
        for ins in product(*[range(lo, hi + 1) for _, lo, hi in fields]):
            if valid is None or valid(ins):
                m = np.zeros(NACT, bool)
                m[rule(ins)] = True
                qs.append((list(ins), ACT, None, None, m))
        return qs, doc
    s = bank.get(name)
    for ins, v in s.questions:
        if s.boolean:
            qs.append((list(ins), YN, None, bool(v), None))
        else:
            assert float(v) == int(v)
            qs.append((list(ins), NUM, int(v), None, None))
    return qs, s.doc


def vec(ins, game=False):
    v = np.zeros(NSLOT, np.float32)
    for i, x in enumerate(ins):
        v[i] = (float(x) if game else float(x) / 7.0)
    return v


class Data:
    """All questions of the taught and untaught tasks as arrays, with the evaluator's knowledge per question."""

    def __init__(self, seed, train_tasks, untaught_tasks, with_game=True, fingers=False):
        self.fingers = fingers
        self.nch = 4 if fingers else 3
        rng = np.random.default_rng(seed)
        self.docs = {}
        rows = []   # (task, x, kind, num, yn, mask, part)
        for n in train_tasks + untaught_tasks:
            qs, doc = task_questions(n)
            self.docs[n] = doc
            idx = np.arange(len(qs))
            taught = n in train_tasks
            if taught and len(qs) >= 16:
                rng.shuffle(idx)
                h = max(1, len(qs) // 4)
                hold, tr = set(idx[:h].tolist()), set(idx[h:].tolist())
            elif taught:
                hold, tr = set(), set(idx.tolist())
            else:
                hold, tr = set(idx.tolist()), set()
            for i, (ins, kind, num, yn, m) in enumerate(qs):
                part = "train" if i in tr else ("hold" if taught else "untaught")
                rows.append((n, vec(ins), kind, num, yn, m, part))
        self.train_tasks = list(train_tasks)
        self.untaught_tasks = list(untaught_tasks)
        if with_game:
            y = yard()
            self.docs[GAME] = GAME_DOC
            idx = np.arange(y.N)
            rng.shuffle(idx)
            sel = idx[:GAME_TRAIN + GAME_HOLD]
            for j, i in enumerate(sel):
                b = y.boards[i]
                me = y.player[i]
                rel = np.where(b == 0, 0, np.where(b == me, 1, -1)).astype(np.float32)   # +1 mine, -1 the other player's
                rows.append((GAME, rel, ACT, None, None, y.good[i].copy(), "train" if j < GAME_TRAIN else "hold"))
            self.train_tasks.append(GAME)
        names = self.train_tasks + self.untaught_tasks
        self.tidx = {n: i for i, n in enumerate(names)}
        self.names = names
        vocab = sorted({w for n in names for w in _tok(self.docs[n])})
        self.vocab = {w: i for i, w in enumerate(vocab)}
        self.V = len(vocab)
        N = len(rows)
        self.N = N
        self.task = np.array([self.tidx[r[0]] for r in rows])
        self.x = np.stack([r[1] for r in rows]).astype(np.float32)
        self.kind = np.array([r[2] for r in rows])
        self.num = np.array([(r[3] if r[3] is not None else 0) for r in rows], np.float32)
        self.yn = np.array([(1.0 if r[4] else 0.0) for r in rows], np.float32)
        self.mask = np.stack([(r[5] if r[5] is not None else np.zeros(NACT, bool)) for r in rows])
        self.part = np.array([r[6] for r in rows])
        self.instr_by_task = np.zeros((len(names), self.V), np.float32)
        for n in names:
            for w in _tok(self.docs[n]):
                self.instr_by_task[self.tidx[n], self.vocab[w]] = 1.0
        # acceptable channels per question: exactly one, set by the kind of true answer
        self.accept = np.zeros((N, self.nch), bool)
        self.accept[np.arange(N), self.kind] = True
        if fingers:   # a task whose true numbers are all between 0 and 10 may also be answered on the ten fingers
            for n in names:
                m = (self.task == self.tidx[n]) & (self.kind == NUM)
                if m.any() and self.num[m].min() >= 0 and self.num[m].max() <= KF:
                    self.accept[m, FING] = True
        self.in_dim = NSLOT + self.V

    def X(self, ids, zero_words=False):
        ins = self.instr_by_task[self.task[ids]]
        if zero_words:
            ins = np.zeros_like(ins)
        return torch.tensor(np.concatenate([self.x[ids], ins], 1))


class Net(nn.Module):
    def __init__(self, in_dim, hidden=128, arm="right", fingers=False):
        super().__init__()
        self.arm = arm
        self.fingers = fingers
        self.l1, self.l2 = nn.Linear(in_dim, hidden), nn.Linear(hidden, hidden)
        self.n_out = 1 if arm == "onech" else 1 + 1 + NACT + (KF if fingers else 0) + (4 if fingers else 3)
        self.out = nn.Linear(hidden, self.n_out)
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(self, x):
        return self.out(torch.tanh(self.l2(torch.tanh(self.l1(x)))))


def split(o):
    if o.shape[1] == 1 + 1 + NACT + KF + 4:
        return dict(number=o[:, 0], yesno=o[:, 1], act=o[:, 2:2 + NACT], fingers=o[:, 2 + NACT:2 + NACT + KF], here=o[:, 2 + NACT + KF:])
    return dict(number=o[:, 0], yesno=o[:, 1], act=o[:, 2:2 + NACT], here=o[:, 2 + NACT:5 + NACT])


def read(d, o, ids, arm):
    """Answer read from the output: returns (channel chosen by the network, right (bool array))."""
    if arm == "onech":
        v = np.rint(o[:, 0].numpy() * NUM_SCALE)
        kind = d.kind[ids]
        right = np.where(kind == NUM, v == d.num[ids],
                np.where(kind == YN, v == d.yn[ids],
                         d.mask[ids][np.arange(len(ids)), np.clip(v, 0, NACT - 1).astype(int)] & (v >= 0) & (v < NACT)))
        return np.zeros(len(ids), int), right
    s = split(o)
    ch = s["here"].argmax(1).numpy()
    num = np.rint(s["number"].numpy() * NUM_SCALE)
    yes = (s["yesno"].numpy() > 0).astype(np.float32)
    slot = s["act"].argmax(1).numpy()
    kind = d.kind[ids]
    ok_num = (ch == NUM) & (kind == NUM) & (num == d.num[ids])
    ok_fing = np.zeros(len(ids), bool)
    if "fingers" in s:
        cnt = (s["fingers"].numpy() > 0).sum(1)
        ok_fing = (ch == FING) & d.accept[ids][:, FING] & (cnt == d.num[ids])
    ok_yn = (ch == YN) & (kind == YN) & (yes == d.yn[ids])
    ok_act = (ch == ACT) & (kind == ACT) & d.mask[ids][np.arange(len(ids)), slot]
    return ch, (ok_num | ok_yn | ok_act | ok_fing)


def value_loss(d, s, ids, chan, B, arm):
    """Supervised loss on the readout of channel chan[i] for question ids[i], only where that channel is acceptable."""
    loss = 0.0
    kind = d.kind[ids]
    ok = d.accept[ids][np.arange(len(ids)), chan]
    m = ok & (chan == NUM)
    if m.any():
        r = torch.tensor(np.nonzero(m)[0])
        loss = loss + F.mse_loss(s["number"][r], torch.tensor(d.num[ids][m] / NUM_SCALE), reduction="sum") / B
    m = ok & (chan == FING)
    if m.any():
        r = torch.tensor(np.nonzero(m)[0])
        th = (np.arange(KF)[None, :] < d.num[ids][m][:, None]).astype(np.float32)
        loss = loss + F.binary_cross_entropy_with_logits(s["fingers"][r], torch.tensor(th), reduction="sum") / B
    m = ok & (chan == YN)
    if m.any():
        r = torch.tensor(np.nonzero(m)[0])
        loss = loss + F.binary_cross_entropy_with_logits(s["yesno"][r], torch.tensor(d.yn[ids][m]), reduction="sum") / B
    m = ok & (chan == ACT)
    if m.any():
        r = torch.tensor(np.nonzero(m)[0])
        mk = d.mask[ids][m].astype(np.float32)
        tgt = torch.tensor(mk / mk.sum(1, keepdims=True))
        lp = F.log_softmax(s["act"][r], 1)
        loss = loss - (tgt * lp).sum() / B
    return loss


def run(seed, arm, train_tasks, untaught_tasks, rounds=500, lr=3e-3, steps_per_round=4, hidden=128, with_game=True,
        stop_all_learned=True, log=None, keep_net=False, fingers=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = Data(seed, train_tasks, untaught_tasks, with_game, fingers)
    net = Net(d.in_dim, hidden, arm, fingers)
    steps_per_round = max(1, min(steps_per_round, int((d.part == 'train').sum())))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    train_ids = np.nonzero(d.part == "train")[0]
    ntask = len(d.train_tasks)
    per_task_n = np.bincount(d.task[train_ids], minlength=len(d.names))[:ntask]
    Xtr = d.X(train_ids)
    learned = [None] * ntask
    t0 = time.time()
    hist = []
    for rd in range(1, rounds + 1):
        perm = rng.permutation(len(train_ids))
        for chunk in np.array_split(perm, steps_per_round):
            ids = train_ids[chunk]
            x = Xtr[chunk]
            o = net(x)
            B = len(ids)
            if arm == "onech":
                kind = d.kind[ids]
                tgt = np.where(kind == NUM, d.num[ids], np.where(kind == YN, d.yn[ids], d.mask[ids].argmax(1))).astype(np.float32)
                loss = F.mse_loss(o[:, 0], torch.tensor(tgt / NUM_SCALE))
            else:
                s = split(o)
                if arm == "fixed":
                    chan = d.kind[ids]    # the outside hand: the program names the channel (the kind's own channel, fingers never used)
                    loss = F.cross_entropy(s["here"], torch.tensor(chan))
                else:
                    chan = torch.multinomial(F.softmax(s["here"].detach(), 1), 1).squeeze(1).numpy()
                    loss = 0.0
                loss = loss + value_loss(d, s, ids, chan, B, arm)
                if arm in ("right", "form"):
                    with torch.no_grad():
                        # the reward refers to the SAMPLED channel
                        num = np.rint(s["number"].numpy() * NUM_SCALE)
                        yes = (s["yesno"].numpy() > 0).astype(np.float32)
                        slot = s["act"].argmax(1).numpy()
                        kind = d.kind[ids]
                        acc = d.accept[ids][np.arange(B), chan]
                        if arm == "form":
                            rew = acc.astype(np.float32)
                        else:
                            fcnt = (s["fingers"].numpy() > 0).sum(1) if "fingers" in s else np.zeros(B)
                            okv = np.where(chan == NUM, num == d.num[ids], np.where(chan == YN, yes == d.yn[ids],
                                           np.where(chan == ACT, d.mask[ids][np.arange(B), slot], fcnt == d.num[ids])))
                            rew = (acc & okv).astype(np.float32)
                        rew = torch.tensor(rew)
                        adv = rew - rew.mean()
                    logp = F.log_softmax(s["here"], 1).gather(1, torch.tensor(chan)[:, None]).squeeze(1)
                    loss = loss - (adv * logp).mean()
                elif arm == "full":
                    loss = loss + F.binary_cross_entropy_with_logits(s["here"], torch.tensor(d.accept[ids].astype(np.float32)), reduction="sum") / B
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            o = net(Xtr)
            ch, right = read(d, o, train_ids, arm)
        wrong = np.bincount(d.task[train_ids][~right], minlength=len(d.names))[:ntask]
        for t in range(ntask):
            if learned[t] is None and wrong[t] == 0:
                learned[t] = rd
        hist.append(int((wrong == 0).sum()))
        if log and rd % 50 == 0:
            log(f"    seed {seed} {arm} round {rd} tasks currently all right {hist[-1]}/{ntask} ({time.time()-t0:.0f}s)")
        if stop_all_learned and hist[-1] == ntask:
            break
    secs = time.time() - t0
    out = dict(seed=seed, arm=arm, rounds_run=rd, secs=secs, n_params=net.n_params, n_train=int(len(train_ids)),
               learned_round=dict(zip(d.train_tasks, learned)), tasks_all_right_history=hist)
    # final evaluation: per task, train / held-back accuracy and channel shares, untaught tasks with and without the words
    with torch.no_grad():
        def ev(part, zero=False):
            ids = np.nonzero(d.part == part)[0]
            if len(ids) == 0:
                return {}
            o = net(d.X(ids, zero))
            ch, right = read(d, o, ids, arm)
            res = {}
            for n in (d.train_tasks if part != "untaught" else d.untaught_tasks):
                m = d.task[ids] == d.tidx[n]
                if not m.any():
                    continue
                res[n] = dict(acc=float(right[m].mean()), acceptable=float(d.accept[ids][m][np.arange(m.sum()), ch[m]].mean()) if arm != "onech" else None,
                              chan=np.bincount(ch[m], minlength=d.nch).tolist(), kind=int(d.kind[ids][m][0]), n=int(m.sum()))
            return res
        out["train_final"], out["hold"], out["untaught"], out["untaught_nowords"] = ev("train"), ev("hold"), ev("untaught"), ev("untaught", True)
        out["train_nowords"] = ev("train", True)
    if keep_net:
        out["net"] = net
        out["data"] = d
    return out
