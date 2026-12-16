"""20261216 outputs agent: a network that chooses its own output channel.

Channels (all present on the network at all times)
  number   1 neuron, linear. Read: the output times 5, rounded to a whole number.
  fingers  10 neurons, sigmoid. Read: how many are above 0.5.
  yesno    1 neuron, sigmoid. Read: above 0.5 means yes.
  action   2 neurons (left, right). Read: the larger one.
  here     4 neurons, one per channel ("I am answering here"). The network's answer is on the
           channel whose `here` neuron is highest.

Evaluator (EVALUATOR below) holds, for each task, only the SET OF ACCEPTABLE FORMS. It marks a
question right when the answer was given on an acceptable channel and the value read is the true
value. It never says which channel to use.

Training signal in the "chosen" arm (no channel is named to the network):
  for each question shown, the network's own `here` neurons give a probability for each channel
  (softmax). One channel c is sampled from them (the network's own choice, with its randomness).
  The evaluator then gives (1) a reward 1 if the answer on c is right under the evaluator, else 0, and
  (2) the true value written in the form c can carry, if c can carry it at all (a count cannot be
  written on a yes-or-no neuron; a negative number cannot be shown on fingers). With (2) the channel
  c is trained to give the value (ordinary supervised loss on c only); with (1) the `here` neurons are
  trained by REINFORCE (reward minus the batch's mean reward, times the log probability of the choice).
Training signal in the "fixed" arms (CONTROL, breaks the rule of no outside hands): the program looks
  up the task and trains the assigned channel supervised and the `here` neurons toward it.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "growing_networks" / "work" / "taskbank"))
import bank  # noqa: E402

CH = ["number", "fingers", "yesno", "action"]
NSLOT = 4          # question input slots
K = 10             # finger neurons
NUM_SCALE = 5.0
OUT_DIM = 1 + K + 1 + 2 + 4
LEFT, RIGHT = "left", "right"

# ---------------------------------------------------------------- tasks (all answers true)
# Two new tasks, defined here (the bank has no action-answer task). Answers are true by definition of the words.
ACTION_TASKS = {
    # (name, fields, rule, instruction)
    "go_to_target": ([("pos", 0, 7), ("target", 0, 7)],
                     lambda x: RIGHT if x[1] > x[0] else LEFT,
                     "A ball is at position a and a target at position b. Push left or right to move the ball toward the target?",
                     lambda x: x[0] != x[1]),
    "stay_inside": ([("pos", 0, 7)],
                    lambda x: LEFT if x[0] >= 4 else RIGHT,
                    "A ball is at position a on a line of 8 positions. Push left or right toward the middle of the line?",
                    None),
    "go_away": ([("pos", 0, 7), ("target", 0, 7)],
                lambda x: LEFT if x[1] > x[0] else RIGHT,
                "A ball is at position a and a danger at position b. Push left or right to move the ball away from the danger?",
                lambda x: x[0] != x[1]),
}

TRAIN = ["n_add", "count4", "n_sub", "add3", "n_max", "n_less", "n_equal", "parity3", "majority3",
         "go_to_target", "stay_inside"]
HELD_OUT = ["n_mul", "n_plus_one_check", "go_away"]
import os  # experiment o4 uses a longer list of never-taught tasks (set CHAN_EXT=1)
if os.environ.get("CHAN_EXT") == "1":
    HELD_OUT = ["n_mul", "add4", "max3", "count3", "n_plus_one_check", "largest_is_first", "between",
                "none3", "within_one", "go_away"]
ALL = TRAIN + HELD_OUT

TASKS = {}   # name -> dict(questions=[(inputs, value)], doc=str, kind=str)
for n in ALL:
    if n in ACTION_TASKS:
        fields, rule, doc, valid = ACTION_TASKS[n]
        from itertools import product
        qs = []
        for ins in product(*[range(lo, hi + 1) for _, lo, hi in fields]):
            if valid is None or valid(ins):
                qs.append((ins, rule(ins)))
        kind = "action"
    else:
        s = bank.get(n)
        qs, doc = list(s.questions), s.doc
        kind = "yesno" if s.boolean else "number"
    TASKS[n] = dict(questions=qs, doc=doc, kind=kind)

# What forms the evaluator accepts for each task (a property of the kind of answer, nothing else)
ACCEPT = {"number": {"number", "fingers"}, "yesno": {"yesno"}, "action": {"action"}}
# number tasks whose answers cannot be shown on fingers (negative or more than K) accept number only
for n, t in TASKS.items():
    acc = set(ACCEPT[t["kind"]])
    if t["kind"] == "number":
        if any((not isinstance(v, (int, np.integer))) or v < 0 or v > K for _, v in t["questions"]):
            acc = {"number"}
    t["accept"] = acc


class Evaluator:
    """Knows the acceptable forms for each task. Never names the channel to use."""

    def accepts(self, task, channel):
        return channel in TASKS[task]["accept"]

    def mark(self, task, channel, value, truth):
        """right iff the channel is acceptable and the value read equals the truth."""
        return self.accepts(task, channel) and value == truth

    def encode(self, channel, truth):
        """The true value written in the form `channel` can carry, or None if it cannot carry it."""
        if channel == "number" and isinstance(truth, (int, np.integer)) and not isinstance(truth, bool):
            return float(truth) / NUM_SCALE
        if channel == "fingers" and isinstance(truth, (int, np.integer)) and not isinstance(truth, bool) and 0 <= truth <= K:
            return [1.0] * int(truth) + [0.0] * (K - int(truth))
        if channel == "yesno" and isinstance(truth, (bool, np.bool_)):
            return 1.0 if truth else 0.0
        if channel == "action" and truth in (LEFT, RIGHT):
            return 0 if truth == LEFT else 1
        return None


EVALUATOR = Evaluator()

# ---------------------------------------------------------------- instruction: a bag of words
_tok = lambda s: re.findall(r"[a-z]+|[-+x*/=<>]|\d", s.lower())
VOCAB = sorted({w for n in ALL for w in _tok(TASKS[n]["doc"])})
VIDX = {w: i for i, w in enumerate(VOCAB)}


def instr(task):
    v = np.zeros(len(VOCAB), dtype=np.float32)
    for w in _tok(TASKS[task]["doc"]):
        v[VIDX[w]] = 1.0
    return v


def qvec(inputs):
    v = np.zeros(NSLOT, dtype=np.float32)
    for i, x in enumerate(inputs):
        v[i] = x / 7.0
    return v


IN_DIM = NSLOT + len(VOCAB)


def build_data(tasks, holdback_seed):
    """Returns per task: train / held-back lists. A quarter of the questions of every task with 16 or more are held back."""
    rng = np.random.default_rng(holdback_seed)
    out = {}
    for n in tasks:
        qs = TASKS[n]["questions"]
        idx = np.arange(len(qs))
        if len(qs) >= 16 and n not in HELD_OUT:
            rng.shuffle(idx)
            h = max(1, len(qs) // 4)
            hold, tr = idx[:h], idx[h:]
        else:
            hold, tr = np.array([], int), idx
        out[n] = dict(train=[qs[i] for i in tr], hold=[qs[i] for i in hold])
    return out


class Net(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.l1 = nn.Linear(IN_DIM, hidden)
        self.l2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, OUT_DIM)
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(self, x):
        return self.out(torch.tanh(self.l2(torch.tanh(self.l1(x)))))


def split(o):
    return dict(number=o[:, 0], fingers=o[:, 1:1 + K], yesno=o[:, 1 + K], action=o[:, 2 + K:4 + K], here=o[:, 4 + K:8 + K])


def read_all(o):
    """For each channel, the value the network states on it, for a batch."""
    s = split(o)
    vals = {}
    vals["number"] = [int(round(float(v) * NUM_SCALE)) for v in s["number"]]
    vals["fingers"] = [int((r > 0).sum()) for r in s["fingers"]]            # sigmoid > 0.5  <=>  logit > 0
    vals["yesno"] = [bool(v > 0) for v in s["yesno"]]
    vals["action"] = [LEFT if r[0] > r[1] else RIGHT for r in s["action"]]
    return vals, s["here"].argmax(1).tolist()


def make_batch(items):
    x = torch.tensor(np.stack([np.concatenate([qvec(q), instr(t)]) for t, q, _ in items]))
    return x


def evaluate(net, data, names):
    """Greedy answers. Returns per task: train_acc, hold_acc, all_train_right, channel shares, per-question channel."""
    res = {}
    with torch.no_grad():
        for n in names:
            r = {}
            for part in ("train", "hold"):
                items = [(n, q, v) for q, v in data[n][part]] if n in data else []
                if not items:
                    r[part] = None
                    continue
                o = net(make_batch(items))
                vals, ch = read_all(o)
                right = [EVALUATOR.mark(n, CH[c], vals[CH[c]][i], items[i][2]) for i, c in enumerate(ch)]
                r[part] = dict(acc=float(np.mean(right)), channels=np.bincount(ch, minlength=4).tolist())
            res[n] = r
    return res


def train_run(seed, arm, rounds=500, lr=3e-3, steps_per_round=4, fixed_dual="number", tasks=TRAIN,
              data_seed=None, log=None):
    """arm: 'chosen' | 'fixed'. In 'fixed' the dual-acceptable tasks use channel `fixed_dual`."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = build_data(ALL, seed if data_seed is None else data_seed)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    items = [(n, q, v) for n in tasks for q, v in data[n]["train"]]
    assigned = {}
    for n in tasks:
        k = TASKS[n]["kind"]
        assigned[n] = {"yesno": "yesno", "action": "action"}.get(k) or (
            "number" if TASKS[n]["accept"] == {"number"} else fixed_dual)
    learned_round = {n: None for n in tasks}
    hist = []
    steps = 0
    for rd in range(1, rounds + 1):
        perm = rng.permutation(len(items))
        for chunk in np.array_split(perm, steps_per_round):
            batch = [items[i] for i in chunk]
            x = make_batch(batch)
            o = net(x)
            s = split(o)
            B = len(batch)
            loss = 0.0
            if arm == "fixed":
                chn = torch.tensor([CH.index(assigned[t]) for t, _, _ in batch])
                loss = loss + F.cross_entropy(s["here"], chn)
                c_used = chn
                reward = None
            else:
                probs = F.softmax(s["here"], 1)
                c_used = torch.multinomial(probs.detach(), 1).squeeze(1)
            # supervised readout on the channel used, when the evaluator can write the truth in that form
            for ci, name in enumerate(CH):
                sel = [i for i in range(B) if int(c_used[i]) == ci and (arm == "fixed" or True)]
                tg, rows = [], []
                for i in sel:
                    t, _, v = batch[i]
                    if arm == "chosen" and not EVALUATOR.accepts(t, name):
                        continue
                    e = EVALUATOR.encode(name, v)
                    if e is None:
                        continue
                    rows.append(i)
                    tg.append(e)
                if not rows:
                    continue
                r = torch.tensor(rows)
                if name == "number":
                    loss = loss + F.mse_loss(s["number"][r], torch.tensor(tg, dtype=torch.float32), reduction="sum") / B
                elif name == "fingers":
                    loss = loss + F.binary_cross_entropy_with_logits(s["fingers"][r], torch.tensor(tg, dtype=torch.float32), reduction="sum") / B
                elif name == "yesno":
                    loss = loss + F.binary_cross_entropy_with_logits(s["yesno"][r], torch.tensor(tg, dtype=torch.float32), reduction="sum") / B
                else:
                    loss = loss + F.cross_entropy(s["action"][r], torch.tensor(tg), reduction="sum") / B
            if arm == "chosen":
                # reward from the evaluator for the sampled channel (with the value read now)
                with torch.no_grad():
                    vals, _ = read_all(o)
                    reward = torch.tensor([1.0 if EVALUATOR.mark(batch[i][0], CH[int(c_used[i])],
                                                               vals[CH[int(c_used[i])]][i], batch[i][2]) else 0.0
                                           for i in range(B)])
                    adv = reward - reward.mean()
                logp = F.log_softmax(s["here"], 1).gather(1, c_used[:, None]).squeeze(1)
                loss = loss - (adv * logp).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            steps += 1
        ev = evaluate(net, data, tasks)
        for n in tasks:
            if learned_round[n] is None and ev[n]["train"]["acc"] == 1.0:
                learned_round[n] = rd
        if log and rd % 50 == 0:
            log(f"  round {rd} learned={sum(v is not None for v in learned_round.values())}/{len(tasks)}")
    final = evaluate(net, data, tasks)
    held = evaluate(net, data, [n for n in HELD_OUT])  # held-out TASKS (never taught)
    # compute: multiplications and additions of training = examples shown x 3 (forward+backward) x multiply-adds per example
    macs_per_example = net.n_params
    compute = rounds * len(items) * 3 * macs_per_example * 2
    return dict(seed=seed, arm=arm, fixed_dual=fixed_dual, learned_round=learned_round, final=final,
                heldout_tasks=held, n_params=net.n_params, train_examples_per_round=len(items),
                compute=compute, assigned=assigned, net=net)
