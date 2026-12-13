"""Round seven, `router`: tasks that need real hidden neurons, separate networks, and a shared network whose per-task gates close.

Torch, one thread. Inputs are 8 bits as +1/-1: a = first four bits, b = last four (binary numbers 0..15).
Questions: all 256. A task is right when every one of the 256 answers has the right sign.

COST LEDGER (multiplications; one forward pass of one question through one task):
  an open hidden neuron costs n_in (its sum) + 1 (its outgoing weight) = 9. A closed (hard 0) neuron costs nothing.
  A ReLU neuron that is open costs 9 even when it turns out silent (honest). Training = 3 x forward per row per step, plus one
  forward per accuracy check (every `check` steps). Same ledger for separate and shared networks. A row is one (task, question).
"""
import os
import sys
import math
import numpy as np
import torch

torch.set_num_threads(1)
N_IN = 8
Q = 256
PER_NEURON = N_IN + 1

_bits = np.array([[(q >> (7 - i)) & 1 for i in range(8)] for q in range(Q)], dtype=np.float32)
X = torch.tensor(2 * _bits - 1)                     # (256, 8) in +-1
A = np.array([int("".join(map(str, b[:4].astype(int))), 2) for b in _bits])
B = np.array([int("".join(map(str, b[4:].astype(int))), 2) for b in _bits])
BITS = _bits.astype(int)


def pm(v):
    return np.where(v, 1.0, -1.0).astype(np.float32)


# ---- task families (skills). Each returns a list of (name, answer +-1 array of 256, param index) -------------------------------------
PROD_T = [6, 12, 20, 30, 45, 60, 80, 100, 130, 160]            # a*b >= t
WRAP_T = [2, 4, 6, 8, 10, 12, 14, 3, 5, 7]                      # (a+b) mod 16 >= t ... ordered below for the code
PAR_MASKS = None


def skill_prod(idx=None):
    out = []
    for i, t in enumerate(PROD_T):
        out.append((f"prod{t}", pm(A * B >= t), i))
    return out


def skill_wrap(idx=None):
    out = []
    ts = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    for i, t in enumerate(ts):
        out.append((f"wrap{t}", pm(((A + B) % 16) >= t), i))
    return out


def skill_band(idx=None):
    """|a - b| mod-like band tasks: (a xor b) as a number >= t, 'xor-number' compares bitwise differences (needs many neurons)."""
    out = []
    ts = [3, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    for i, t in enumerate(ts):
        out.append((f"xornum{t}", pm((A ^ B) >= t), i))
    return out


SKILLS = {"prod": skill_prod, "wrap": skill_wrap, "xornum": skill_band}


def make_tasks(skill_names=("prod", "wrap", "xornum"), n_per=None):
    names, Y, skill, param, code = [], [], [], [], []
    P = 10
    for s, sn in enumerate(skill_names):
        ts = SKILLS[sn]()
        if n_per:
            ts = ts[:n_per]
        for nm, y, i in ts:
            names.append(nm)
            Y.append(y)
            skill.append(s)
            param.append(i)
            c = np.zeros(len(skill_names) + P - 1, dtype=np.float32)
            c[:len(skill_names)] = -1
            c[s] = 1
            c[len(skill_names):] = pm(np.arange(1, P) <= i)         # thermometer of the parameter index
            code.append(c)
    return dict(names=names, Y=torch.tensor(np.stack(Y)), skill=np.array(skill), param=np.array(param), code=torch.tensor(np.stack(code)))


# ---- separate networks, batched: independent nets trained at the same time ---------------------------------------------------------
def train_batch(Yb, H, act, seeds, lr, max_steps=3000, check=10):
    """Yb: (N,256) +-1 answers. Train N independent one-hidden-layer nets of size H (no direct path) at once.
    Returns steps_to_success (N,) (max_steps+? if never) and success (N,) bool. Cost of a net = steps x rows x 3 x forward + checks."""
    N = Yb.shape[0]
    g = torch.Generator().manual_seed(int(seeds))
    W1 = (torch.randn(N, N_IN, H, generator=g) / math.sqrt(N_IN)).requires_grad_(True)
    b1 = (torch.zeros(N, 1, H) + (0.1 if act == "relu" else 0.0)).requires_grad_(True)
    v = (torch.randn(N, H, 1, generator=g) * 0.5).requires_grad_(True)
    c = torch.zeros(N, 1, 1, requires_grad=True)
    opt = torch.optim.Adam([W1, b1, v, c], lr=lr)
    Xb = X[None].expand(N, Q, N_IN)
    first = torch.full((N,), -1)
    y = Yb[:, :, None]
    for step in range(1, max_steps + 1):
        pre = torch.bmm(Xb, W1) + b1
        a = torch.tanh(pre) if act == "tanh" else torch.relu(pre)
        z = torch.bmm(a, v) + c
        if step % check == 0:
            ok = ((z > 0) == (y > 0)).all(dim=1).all(dim=1)
            newly = ok & (first < 0)
            first[newly] = step
            if bool((first >= 0).all()):
                break
        loss = torch.nn.functional.softplus(-y * z).mean(dim=(1, 2)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return first


def row_cost(H):
    return Q * H * PER_NEURON + Q * 1.0          # + the answer bias


def separate_search(Y, seed, sizes=(1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24), acts=("relu", "tanh"), lrs=(0.03, 0.1), restarts=3, max_steps=3000, check=10):
    """For every task, the smallest hidden size (over `sizes`, both activations, tried in order of size) that learns it within `restarts` tries.
    Every try is charged (training 3 x forward per step + a forward every check steps) until it succeeded or ran out; tries at sizes that
    failed are charged in full. Best setting per task = the cheapest successful total. Returns per-task dict lists.
    Sizes are searched ascending, activation/lr combos are searched in parallel per size and the cheapest successful combo is taken
    (so the separate side is tuned over activation and learning rate, as ROUND7 requires)."""
    K = Y.shape[0]
    total_search = np.zeros(K)          # compute of all tries at all sizes up to and including the winning size (over all combos)
    final = np.full(K, np.nan)
    hidden = np.zeros(K, dtype=int)
    done = np.zeros(K, dtype=bool)
    best_act = [None] * K
    best_lr = [None] * K
    for H in sizes:
        rem = np.where(~done)[0]
        if len(rem) == 0:
            break
        combos = [(a, l) for a in acts for l in lrs]
        # success step per (task, combo, restart)
        steps = np.full((len(rem), len(combos), restarts), -1)
        for ci, (act, lr) in enumerate(combos):
            for r in range(restarts):
                first = train_batch(Y[rem], H, act, seed * 100003 + H * 101 + ci * 7 + r, lr, max_steps, check)
                steps[:, ci, r] = first.numpy()
        rc = row_cost(H)
        for j, t in enumerate(rem):
            # cost of one try: success at step s costs s*3*rc + (s/check)*rc ; fail costs max_steps equivalent
            def try_cost(s):
                s = max_steps if s < 0 else s
                return s * 3 * rc + (s // check) * rc
            best = None
            for ci, (act, lr) in enumerate(combos):
                tot = 0.0
                ok = False
                for r in range(restarts):
                    tot += try_cost(steps[j, ci, r])
                    if steps[j, ci, r] >= 0:
                        ok = True
                        break
                if ok and (best is None or tot < best[0]):
                    best = (tot, act, lr)
                total_search[t] += tot
            if best is not None:
                done[t] = True
                final[t] = best[0]
                hidden[t] = H
                best_act[t], best_lr[t] = best[1], best[2]
    return dict(hidden=hidden, kept=done, final=final, search=total_search, act=best_act, lr=best_lr)


def separate_per_question(hidden):
    return float(np.mean(hidden * PER_NEURON + 1))


# ---- shared network with per-task gates --------------------------------------------------------------------------------------------
class Shared:
    """One hidden layer of H neurons shared by K tasks, one shared answer neuron, per-task gate s[t,h] (soft in [0,1] while training,
    hard 0/1 afterwards). A hard gate of 0 means the neuron is skipped for that task: no sum, no outgoing multiply."""

    def __init__(self, K, H, act, seed, use_G=False):
        g = torch.Generator().manual_seed(int(seed))
        self.K, self.H, self.act, self.use_G = K, H, act, use_G
        self.W1 = (torch.randn(N_IN, H, generator=g) / math.sqrt(N_IN)).requires_grad_(True)
        self.b1 = (torch.zeros(H) + (0.1 if act == "relu" else 0.0)).requires_grad_(True)
        self.v = (torch.randn(H, generator=g) * 0.5).requires_grad_(True)
        self.c = torch.zeros(1, requires_grad=True)
        self.s = (torch.ones(K, H) + 0.1 * torch.randn(K, H, generator=g)).requires_grad_(True)
        self.hard = None                    # (K,H) 0/1 mask once hardened
        self.params_w = [self.W1, self.b1, self.v, self.c]
        if use_G:
            self.G = (torch.randn(K, H, generator=g) * 0.1).requires_grad_(True)     # a bias per task and neuron (no multiplications)
            self.params_w.append(self.G)

    def mask(self, soft=True, tasks=None):
        m = self.s.clamp(0, 1) if (soft and self.hard is None) else self.hard.float()
        return m if tasks is None else m[tasks]

    def z(self, m, tasks=None):
        pre = X @ self.W1 + self.b1
        if self.use_G:
            pre = pre[None] + (self.G if tasks is None else self.G[tasks])[:, None, :]                                  # (T,Q,H)
            a = torch.tanh(pre) if self.act == "tanh" else torch.relu(pre)
            return torch.einsum("tqh,th->qt", a, m * self.v) + self.c
        a = torch.tanh(pre) if self.act == "tanh" else torch.relu(pre)
        return a @ (m * self.v).t() + self.c            # (Q, T)

    def acc_ok(self, Y, hard=True):
        m = self.hard.float() if hard else (self.s.detach().clamp(0, 1) > 0.5).float()
        with torch.no_grad():
            z = self.z(m)
        return ((z > 0) == (Y.t() > 0)).all(dim=0)       # (K,) task right on every question

    def open_counts(self, m=None):
        m = self.hard if m is None else m
        return m.sum(1)

    def per_question_cost(self):
        return float((self.hard.sum(1).float() * PER_NEURON + 1).mean())


def train_shared(net, Y, lr=0.03, lam=0.0, warm=200, max_steps=6000, check=10, tasks=None, train_w=True, fix_hard=False, ramp=400,
                 stop_when_all=True, lam_skill=0.0, skill_of=None, log=0, hard_fwd=True, lr_s=0.01):
    """Train weights (and soft gates unless fix_hard). Returns dict(steps, train_compute). Compute counted on the mask actually used:
    soft stage counts a neuron open when its gate is above 0 (it still gets multiplied by the gate: +1), hard stage as the ledger says."""
    K = net.K
    tasks = torch.arange(K) if tasks is None else torch.as_tensor(tasks)
    params = list(net.params_w) if train_w else []
    if not fix_hard:
        params.append(net.s)
    if fix_hard:
        opt = torch.optim.Adam(params, lr=lr)
    else:
        opt = torch.optim.Adam([dict(params=[p_ for p_ in params if p_ is not net.s], lr=lr), dict(params=[net.s], lr=lr_s)])
    comp = 0.0
    done = False
    for step in range(1, max_steps + 1):
        if fix_hard:
            m = net.hard.float()[tasks]
        else:
            sf = net.s[tasks]
            if hard_fwd:
                m = (sf > 0.5).float() + sf - sf.detach()               # forward is the hard 0/1 gate, gradient passes straight through
            else:
                m = sf + (sf.clamp(0, 1) - sf).detach()                 # straight-through clamp: forward in [0,1], gradient passes
        z = net.z(m, tasks)
        y = Y[tasks].t()
        row_open = ((m.detach() > 0.25).float().sum(1) * (PER_NEURON + (0 if (fix_hard or hard_fwd) else 1)) + 1).sum() * Q
        comp += 3 * float(row_open)
        if step % check == 0:
            comp += float(row_open)
            okm = ((z.detach() > 0) == (y > 0)).all(dim=0) if fix_hard else None
            if not fix_hard:
                mh = (net.s.detach().clamp(0, 1)[tasks] > 0.5).float()
                with torch.no_grad():
                    zh = net.z(mh, tasks)
                okm = ((zh > 0) == (y > 0)).all(dim=0)
            if stop_when_all and bool(okm.all()) and step > warm:
                done = True
                break
        if log and step % log == 0:
            print('  step', step, 'open', float((m.detach() > 0.25).float().sum(1).mean()), 'right', int(((z.detach() > 0) == (y > 0)).all(dim=0).sum()), flush=True)
        loss = torch.nn.functional.softplus(-y * z).mean()
        if lam > 0 and not fix_hard:
            r = min(1.0, max(0.0, (step - warm) / ramp))
            with torch.no_grad():
                right = ((z > 0) == (y > 0)).all(dim=0).float()          # tasks answered right on every question right now
            loss = loss + r * lam * (m.sum(1) * right).mean()
        opt.zero_grad()
        loss.backward()
        if not fix_hard and step <= warm:
            net.s.grad = None
        opt.step()
        if not fix_hard:
            with torch.no_grad():
                net.s.clamp_(-0.5, 1.5)
    return dict(steps=step, compute=comp, done=done)


def harden(net, thr=0.5):
    net.hard = (net.s.detach() > thr)
    return net.hard


def greedy_remove(net, Y, order_by="contribution", passes=1):
    """Close gates one at a time, per task, keeping a closure only if the task stays right on all 256 questions. Gates of different tasks
    do not interact (weights are not changed), so each task is handled alone. Returns the compute spent (forward passes of that task's 256
    questions for each trial, counted at the trial's open count)."""
    comp = 0.0
    with torch.no_grad():
        pre0 = X @ net.W1 + net.b1
        K = net.K
        for t in range(K):
            pre = pre0 + (net.G[t] if net.use_G else 0.0)
            a = torch.tanh(pre) if net.act == "tanh" else torch.relu(pre)       # (Q,H)
            contrib = a * net.v                                                    # (Q,H) additive pieces of z
            m = net.hard[t].clone()
            y = Y[t] > 0
            # try neurons with the smallest total |contribution| first
            imp = contrib.abs().mean(0)
            idx = [int(h) for h in torch.argsort(imp) if bool(m[h])]
            for h in idx:
                m2 = m.clone()
                m2[h] = False
                z = contrib[:, m2].sum(1) + net.c
                comp += float(m2.sum() * PER_NEURON + 1) * Q          # evaluating the trial costs one forward pass of its 256 questions
                if bool(((z > 0) == y).all()):
                    m = m2
            net.hard[t] = m
    return comp


def overlap(net, skill):
    m = net.hard.cpu().numpy()
    K = m.shape[0]
    same, diff = [], []
    for i in range(K):
        for j in range(i + 1, K):
            u = (m[i] | m[j]).sum()
            jac = (m[i] & m[j]).sum() / u if u else np.nan
            (same if skill[i] == skill[j] else diff).append(jac)
    return float(np.nanmean(same)), float(np.nanmean(diff))
