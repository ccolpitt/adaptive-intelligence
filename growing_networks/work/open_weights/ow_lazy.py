"""Round four, open-weights: teach many tasks one after another to one network.

One network: 5 input nodes (+1/-1 codes), a growing single layer of tanh hidden
nodes that read the inputs, one output node per task that reads the hidden nodes
and the inputs directly. Hidden nodes do NOT read hidden nodes here.
Loss: cross-entropy (sigmoid on the output logit). Optimiser: Adam, state reset
at the start of each phase and whenever the node set changes. A task is learned
when all 32 questions are right (sign of the logit).

Arms (what is different):
  freeze   : after a task is learned, hidden nodes whose ablation changes its
             answers are frozen for ever (incoming weights and bias), and its
             output column is never trained again. Unused new nodes are removed.
  review   : nothing frozen. Every `test_every` steps all old tasks are tested;
             any that slipped joins the training batch until right again.
  mixed    : nothing frozen. Every step trains the new task plus `k` old ones
             chosen by `policy` (rr round robin, lru least recently trained,
             low lowest accuracy at the last test).
  joint    : nothing frozen. New task alone; after every `jk` tasks (and after
             the last) all tasks so far are taught together until all are
             right, then nodes nothing needs are removed.
  together : all tasks taught together from the start, then idle nodes removed.
Open arms finish a phase only when the new task AND every old task are right at
a confirming test; freeze finishes when the new task is right.

Work ledger (round-four definition, section 4 of wiki/Formal definitions.md):
 compute = multiply-adds performed: a forward pass of the 32 questions through
   the hidden layer and the outputs in use; a training step adds the backward
   pass over trainable connections (2 multiply-adds each); tests, ablation
   checks, candidate nodes and pruning checks are all charged.
 memory  = stored numbers: weights and biases of the network plus Adam state
   (2 numbers per trainable number in the current batch); the PEAK is reported.
"""
from __future__ import annotations

import numpy as np

N_IN = 5
XS = np.array([[1.0 if (i >> b) & 1 else -1.0 for b in range(N_IN)] for i in range(32)])
BITS = np.array([[(i >> b) & 1 for b in range(N_IN)] for i in range(32)], dtype=float)
NQ = 32

OPS = {
    "and": lambda a, b: a * b,
    "or": lambda a, b: np.maximum(a, b),
    "xor": lambda a, b: np.abs(a - b),
    "xnor": lambda a, b: 1 - np.abs(a - b),
    "andnot": lambda a, b: a * (1 - b),
    "nand": lambda a, b: 1 - a * b,
}


def make_tasks(family, n, rng, max_depth=3):
    """(n, 32) array of 0/1 answers, in teaching order.
    random : random truth tables on 5 inputs.
    related: each task is a two-operand logic operation whose operands are inputs
             or EARLIER tasks (70% of the time one operand is a recent task), up
             to depth 3, so later tasks are built from earlier ones."""
    seen = {tuple(BITS[:, b].astype(int)) for b in range(N_IN)}
    seen |= {tuple(1 - BITS[:, b].astype(int)) for b in range(N_IN)}
    out = []
    if family == "random":
        while len(out) < n:
            t = rng.integers(0, 2, NQ)
            k = tuple(t)
            if t.sum() in (0, NQ) or k in seen:
                continue
            seen.add(k)
            out.append(t.astype(float))
        return np.array(out)
    sigs = [BITS[:, b] for b in range(N_IN)]
    dep = [0] * N_IN
    names = list(OPS)
    tries = 0
    while len(out) < n:
        tries += 1
        if tries > 50000:
            raise RuntimeError("cannot build related tasks")
        if out and rng.random() < 0.7:
            back = int(min(len(out) - 1, rng.geometric(0.35) - 1))
            i = N_IN + len(out) - 1 - back
        else:
            i = int(rng.integers(0, len(sigs)))
        j = int(rng.integers(0, N_IN)) if rng.random() < 0.6 else int(rng.integers(0, len(sigs)))
        if i == j:
            continue
        d = 1 + max(dep[i], dep[j])
        if d > max_depth:
            continue
        t = OPS[names[int(rng.integers(len(names)))]](sigs[i], sigs[j])
        k = tuple(t.astype(int))
        if t.sum() in (0, NQ) or k in seen:
            continue
        seen.add(k)
        sigs.append(t)
        dep.append(d)
        out.append(t)
    return np.array(out)


class Ledger:
    def __init__(self):
        self.compute = 0.0
        self.peak_mem = 0.0
        self.steps = 0

    def mem(self, v):
        self.peak_mem = max(self.peak_mem, v)


def sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))


class Net:
    def __init__(self, rng, led, T, cap=10 ** 9, lr=0.05):
        self.rng, self.led, self.T, self.cap, self.lr = rng, led, T, cap, lr
        self.H = 0
        self.Wi = np.zeros((N_IN, 0))
        self.bi = np.zeros(0)
        self.Wo = np.zeros((0, T))
        self.Wd = np.zeros((N_IN, T))
        self.bo = np.zeros(T)
        self.born = []
        self.next_id = 0
        self.frozen = np.zeros(0, bool)
        self.n_tasks = 0
        self.reset_adam()

    def params(self):
        return N_IN * self.H + self.H + (self.H + N_IN + 1) * self.n_tasks

    def trainable_params(self, k):
        free = int((~self.frozen).sum())
        return free * (N_IN + 1) + k * (self.H + N_IN + 1)

    def reset_adam(self):
        self.m, self.v, self.t = {}, {}, 0

    def add_output(self):
        self.n_tasks += 1
        self.Wd[:, self.n_tasks - 1] = self.rng.normal(0, 0.1, N_IN)

    def add_node(self, Y, cols, cands=8):
        """best of `cands` random nodes by match with the remaining error of `cols`;
        its output weights start at 0, so adding it changes no answer."""
        if self.H >= self.cap:
            return False
        A = self.rng.normal(0, 0.8, (N_IN, cands))
        hh = np.tanh(XS @ A)
        R = sigmoid(self.logits(cols)) - Y[:, cols]
        sc = np.abs(hh.T @ R).sum(1) / (np.linalg.norm(hh, axis=0) + 1e-9)
        a = A[:, int(np.argmax(sc))]
        self.led.compute += NQ * N_IN * cands + NQ * (N_IN * self.H + len(cols) * (self.H + N_IN + cands))
        self.Wi = np.concatenate([self.Wi, a[:, None]], 1)
        self.bi = np.append(self.bi, 0.0)
        self.Wo = np.concatenate([self.Wo, np.zeros((1, self.T))], 0)
        self.born.append(self.next_id)
        self.next_id += 1
        self.frozen = np.append(self.frozen, False)
        self.H += 1
        self.reset_adam()
        self.led.mem(self.params() + 2 * self.trainable_params(len(cols)))
        return True

    def remove_nodes(self, idx):
        keep = np.ones(self.H, bool)
        keep[list(idx)] = False
        self.Wi, self.bi, self.Wo = self.Wi[:, keep], self.bi[keep], self.Wo[keep]
        self.born = [b for b, k in zip(self.born, keep) if k]
        self.frozen = self.frozen[keep]
        self.H = int(keep.sum())
        self.reset_adam()

    def hidden(self):
        return np.tanh(XS @ self.Wi + self.bi)

    def logits(self, cols, h=None):
        h = self.hidden() if h is None else h
        return h @ self.Wo[:, cols] + XS @ self.Wd[:, cols] + self.bo[cols]

    def correct(self, Y, cols):
        """right questions per task; charged as one forward pass"""
        cols = list(cols)
        self.led.compute += NQ * (N_IN * self.H + len(cols) * (self.H + N_IN))
        z = self.logits(cols)
        return ((z > 0) == (Y[:, cols] > 0.5)).sum(0)

    def step(self, Y, cols, train_hidden=True, free_mask=None):
        cols = list(cols)
        h = self.hidden()
        z = self.logits(cols, h)
        y = Y[:, cols]
        p = sigmoid(z)
        right = ((z > 0) == (y > 0.5)).sum(0)
        dz = (p - y) / NQ
        free = (~self.frozen) if train_hidden else np.zeros(self.H, bool)
        if free_mask is not None:
            free = free & free_mask
        grads = {"Wo": h.T @ dz, "Wd": XS.T @ dz, "bo": dz.sum(0)}
        if self.H and free.any():
            dh = (dz @ self.Wo[:, cols].T) * (1 - h ** 2)
            grads["Wi"] = (XS.T @ dh) * free
            grads["bi"] = dh.sum(0) * free
        self.t += 1
        t, lr, b1, b2, eps = self.t, self.lr, 0.9, 0.999, 1e-8
        key = tuple(cols)
        for name, g in grads.items():
            kk = (name, key) if name in ("Wo", "Wd", "bo") else name
            m = self.m.get(kk)
            if m is None or m.shape != g.shape:
                m, v = np.zeros_like(g), np.zeros_like(g)
            else:
                v = self.v[kk]
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            self.m[kk], self.v[kk] = m, v
            d = lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
            if name == "Wo":
                self.Wo[:, cols] -= d
            elif name == "Wd":
                self.Wd[:, cols] -= d
            elif name == "bo":
                self.bo[cols] -= d
            elif name == "Wi":
                self.Wi -= d * free[None, :]
            else:
                self.bi -= d * free
        k = len(cols)
        nfree = int(free.sum())
        self.led.compute += NQ * (N_IN * self.H + k * (self.H + N_IN)) + \
            2 * NQ * (nfree * N_IN + k * (self.H + N_IN))
        self.led.steps += 1
        self.led.mem(self.params() + 2 * (nfree * (N_IN + 1) + k * (self.H + N_IN + 1)))
        return right

    def ablate(self, Y, cols):
        """ablation effect, in questions, of setting each hidden node's activation to 0,
        per task in `cols`; shape (H, len(cols))."""
        cols = list(cols)
        h = self.hidden()
        base = self.logits(cols, h)
        yb = Y[:, cols] > 0.5
        r0 = ((base > 0) == yb).sum(0)
        eff = np.zeros((self.H, len(cols)), int)
        for j in range(self.H):
            z = base - np.outer(h[:, j], self.Wo[j, cols])
            eff[j] = r0 - ((z > 0) == yb).sum(0)
        self.led.compute += NQ * (N_IN * self.H + len(cols) * (self.H + N_IN)) + NQ * self.H * len(cols) * 2
        return eff


def stall_grow(net, Y, cols, hist, wrong, W):
    """add a node if the count of wrong questions in the batch has not reached a new
    low for W steps"""
    hist.append(wrong)
    if len(hist) > W and min(hist[-W:]) >= min(hist[:-W]) and wrong > 0:
        net.add_node(Y, cols)
        hist.clear()


def prune(net, Y, cols, protected_frozen=False):
    """remove hidden nodes, least ablation effect first, while no task loses a right answer.
    Under freezing the network keeps its frozen nodes except those with zero effect."""
    cols = list(cols)
    if not cols or net.H == 0:
        return
    base = net.correct(Y, cols)
    eff = net.ablate(Y, cols).sum(1)
    ids = [net.born[int(j)] for j in np.argsort(eff, kind="stable")]
    for bid in ids:
        j = net.born.index(bid)
        saved = (net.Wi.copy(), net.bi.copy(), net.Wo.copy(), list(net.born), net.frozen.copy(), net.H)
        net.remove_nodes([j])
        if (net.correct(Y, cols) < base).any():
            net.Wi, net.bi, net.Wo, net.born, net.frozen, net.H = saved
            net.reset_adam()


FAILS = []


def phase(net, Y, new, arm, P, max_steps):
    old = list(range(new))
    W = P.get("window", 50)
    te = P.get("test_every", 10)
    k = min(P.get("k", 2), len(old))
    policy = P.get("policy", "rr")
    hist, rr, slipped = [], 0, []
    last_acc = {t: NQ for t in old}
    last_trained = {t: 0 for t in old}
    lazy_open = False
    start_id = net.next_id
    for s in range(1, max_steps + 1):
        if arm in ("freeze", "new_only"):
            batch = [new]
        elif arm == "review":
            batch = [new] + slipped
        elif arm == "mixed":
            if policy == "rr":
                sel = [old[(rr + i) % len(old)] for i in range(k)] if old else []
                rr = (rr + k) % max(1, len(old))
            elif policy == "lru":
                sel = sorted(old, key=lambda t: last_trained[t])[:k]
            else:
                sel = sorted(old, key=lambda t: (last_acc[t], last_trained[t]))[:k]
            for t in sel:
                last_trained[t] = s
            batch = [new] + sel
        elif arm == "lazy":
            batch = [new] + (slipped if lazy_open else [])
        else:
            raise ValueError(arm)
        if arm == "lazy" and not lazy_open and old:
            right = net.step(Y, batch, free_mask=np.array([b >= start_id for b in net.born], bool))
        else:
            right = net.step(Y, batch)
        for t, r in zip(batch[1:], right[1:]):
            last_acc[t] = int(r)
        if (arm in ("review", "mixed") or (arm == "lazy" and lazy_open)) and old and s % te == 0:
            acc = net.correct(Y, old)
            last_acc.update({t: int(a) for t, a in zip(old, acc)})
            slipped = [t for t in old if last_acc[t] < NQ]
        if right[0] == NQ and net.correct(Y, [new])[0] < NQ:
            right[0] = NQ - 1       # the step's count is from before the update; confirm after it
        if right[0] == NQ:
            if arm in ("freeze", "new_only") or not old:
                return s
            if arm in ("review", "lazy") and slipped and s % te != 0:
                pass
            else:
                acc = net.correct(Y, old)
                last_acc.update({t: int(a) for t, a in zip(old, acc)})
                slipped = [t for t in old if last_acc[t] < NQ]
                if not slipped:
                    return s
        if arm == "lazy" and old:
            # closed mode: only nodes grown in this phase train (old nodes and old outputs
            # untouched). On a stall, open every node, reviewing slipped tasks. On a second
            # stall, add a node and close again.
            hist.append(sum(NQ - int(r) for r in right))
            if len(hist) > W and min(hist[-W:]) >= min(hist[:-W]):
                hist.clear()
                if lazy_open:
                    net.add_node(Y, batch)
                    lazy_open = False
                else:
                    lazy_open = True
                    net.reset_adam()
            continue
        stall_grow(net, Y, batch, hist, sum(NQ - int(r) for r in right), W)
    FAILS.append(("phase", arm, new))
    return None


def joint_phase(net, Y, cols, P, max_steps):
    cols = list(cols)
    hist = []
    W = P.get("window", 50)
    for s in range(1, max_steps + 1):
        right = net.step(Y, cols)
        if (right == NQ).all() and (net.correct(Y, cols) == NQ).all():
            return s
        stall_grow(net, Y, cols, hist, int((NQ - right).sum()), W)
    FAILS.append(("joint", len(cols)))
    return None


def freeze_after(net, Y, new):
    """Cut the new task's connections from hidden nodes it does not need (least ablation
    effect first, each cut kept only if the task stays learned), then freeze every hidden
    node it still reads. Unfrozen nodes it no longer reads and no one else reads are removed."""
    eff = net.ablate(Y, [new])[:, 0]
    for j in [int(j) for j in np.argsort(eff, kind="stable")]:
        if net.Wo[j, new] == 0:
            continue
        w = net.Wo[j, new]
        net.Wo[j, new] = 0.0
        if net.correct(Y, [new])[0] < NQ:
            net.Wo[j, new] = w
    reads = net.Wo[:, :new + 1] != 0
    for j in range(net.H):
        if reads[j, new]:
            net.frozen[j] = True
    dead = [j for j in range(net.H) if not net.frozen[j] and not reads[j].any()]
    if dead:
        net.remove_nodes(dead)
    net.reset_adam()


def run(arm, family, n, seed, P=None, cap=10 ** 9, max_steps=3000):
    """Teach n tasks. Tasks depend only on (family, n, seed); arms share them."""
    P = dict(P or {})
    FAILS.clear()
    trng = np.random.default_rng([seed, 1, n, 0 if family == "random" else 1])
    Y = make_tasks(family, n, trng).T.copy()
    rng = np.random.default_rng([seed, 2, n])
    led = Ledger()
    learned_id = []
    net = Net(rng, led, n, cap=cap, lr=P.get("lr", 0.05))
    if arm == "together":
        for _ in range(n):
            net.add_output()
        net.add_node(Y, list(range(n)))
        joint_phase(net, Y, range(n), P, max_steps * 4)
        prune(net, Y, range(n))
    else:
        jk = P.get("jk", 4)
        for i in range(n):
            learned_id.append(None)
            net.add_output()
            if net.H == 0:
                net.add_node(Y, [i])
            if arm == "joint":
                phase(net, Y, i, "new_only", P, max_steps)
                if (i + 1) % jk == 0 or i == n - 1:
                    net.reset_adam()
                    joint_phase(net, Y, range(i + 1), P, max_steps * 2)
                    prune(net, Y, range(i + 1))
            else:
                phase(net, Y, i, arm, P, max_steps)
            if arm == "freeze":
                freeze_after(net, Y, i)
            learned_id[i] = net.next_id      # nodes with a birth id >= this came after task i
        if arm != "joint":
            prune(net, Y, range(n))
    right = net.correct(Y, range(n))
    return dict(arm=arm, family=family, n=n, seed=seed, kept=int((right == NQ).sum()),
                hidden=net.H, compute=led.compute, memory=led.peak_mem, steps=led.steps,
                final_params=net.params(), fails=list(FAILS), learned_id=learned_id, net=net, Y=Y)
