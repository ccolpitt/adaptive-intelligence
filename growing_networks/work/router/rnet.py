"""The shared network used for the registered runs (r002 on).

  pre[t,q,h] = x[q] . W1[:,h] + b1[h] + G[t,h]          W1, b1 shared; G a bias per task and neuron (an addition, no multiplication)
  a          = tanh(pre)
  z[t,q]     = sum_h M[t,h] * U[t,h] * a[t,q,h] + c[t]    M = hard gate 0/1 per task and neuron, U = the task's outgoing weight
A neuron with M[t,h] = 0 is skipped for task t: its sum is not computed and its outgoing weight is not used.
Cost per question of task t: (number of open gates of t) x (8 + 1) + 0 for the answer bias addition (we add 1 for symmetry with the
separate ledger). Training: 3 x forward rows per step, + 1 forward per check. Open gates counted as in the hard mask (during the
penalty phase every gate is open and charged).
"""
import math
import numpy as np
import torch
from rlib import X, Q, N_IN, PER_NEURON

torch.set_num_threads(1)


class RNet:
    def __init__(self, K, H, seed, code=None, gate_from=None):
        g = torch.Generator().manual_seed(int(seed))
        self.K, self.H = K, H
        self.W1 = (torch.randn(N_IN, H, generator=g) / math.sqrt(N_IN)).requires_grad_(True)
        self.b1 = torch.zeros(H, requires_grad=True)
        self.G = (torch.randn(K, H, generator=g) * 0.1).requires_grad_(True)
        self.U = (torch.randn(K, H, generator=g) / math.sqrt(H)).requires_grad_(True)
        self.c = torch.zeros(K, requires_grad=True)
        self.M = torch.ones(K, H, dtype=torch.bool)
        self.params = [self.W1, self.b1, self.G, self.U, self.c]

    def z(self, tasks=None, M=None):
        tasks = torch.arange(self.K) if tasks is None else tasks
        M = self.M[tasks] if M is None else M
        pre = (X @ self.W1 + self.b1)[None] + self.G[tasks][:, None, :]
        a = torch.tanh(pre)
        return torch.einsum("tqh,th->tq", a, M.float() * self.U[tasks]) + self.c[tasks][:, None], a

    def ok(self, Y, tasks=None):
        tasks = torch.arange(self.K) if tasks is None else tasks
        with torch.no_grad():
            z, _ = self.z(tasks)
        return ((z > 0) == (Y[tasks] > 0)).all(1)

    def per_question(self):
        return float((self.M.sum(1).float() * PER_NEURON + 1).mean())

    def snapshot(self):
        return [p.detach().clone() for p in self.params], self.M.clone()

    def restore(self, s):
        with torch.no_grad():
            for p, v in zip(self.params, s[0]):
                p.copy_(v)
        self.M = s[1].clone()


def fit(net, Y, lr=0.03, max_steps=6000, check=10, lam=0.0, lam_from_right=True, tasks=None, min_steps=0, frozen=None, params=None, col_frozen=None):
    """Train until every task in `tasks` is right on every question (checked every `check` steps). lam: L1 cost on the outgoing
    weights of open gates of tasks that are already right (so the cost can only act once a task is learned). frozen: (K,H) bool of
    gates whose U, G may not change (for teaching in sequence). Returns dict(done, steps, compute)."""
    tasks = torch.arange(net.K) if tasks is None else torch.as_tensor(tasks)
    ps = net.params if params is None else params
    opt = torch.optim.Adam(ps, lr=lr)
    y = Y[tasks]
    comp = 0.0
    done = False
    step = 0
    for step in range(1, max_steps + 1):
        z, a = net.z(tasks)
        rows = float((net.M[tasks].sum(1).float() * PER_NEURON + 1).sum()) * Q
        comp += 3 * rows
        right = ((z.detach() > 0) == (y > 0)).all(1)
        if step % check == 0:
            comp += rows
            if bool(right.all()) and step >= min_steps:
                done = True
                break
        loss = torch.nn.functional.softplus(-y * z).mean()
        if lam > 0:
            w = right.float() if lam_from_right else torch.ones(len(tasks))
            loss = loss + lam * ((net.U[tasks].abs() * net.M[tasks].float()).sum(1) * w).mean()
        opt.zero_grad()
        loss.backward()
        if frozen is not None:
            for p in (net.U, net.G):
                if p.grad is not None:
                    p.grad[frozen] = 0.0
        if col_frozen is not None:
            net.W1.grad[:, col_frozen] = 0.0
            net.b1.grad[col_frozen] = 0.0
        opt.step()
    return dict(done=done, steps=step, compute=comp)


def importance(net, t):
    with torch.no_grad():
        a = torch.tanh(X @ net.W1 + net.b1 + net.G[t])
        return (a * net.U[t]).abs().mean(0) * net.M[t].float()


def harden(net, rel=0.05):
    """Close the gates whose mean |contribution| is below rel x the task's largest."""
    for t in range(net.K):
        imp = importance(net, t)
        net.M[t] &= imp > rel * imp.max()


def prune(net, Y, frac=0.2, ft_steps=1500, lr=0.02, max_rounds=40, tasks=None, frozen=None, verbose=False, col_frozen=None):
    """Prune-retrain: close the frac least important open gates of every task, fine-tune; if not all right, restore and halve frac."""
    tasks = list(range(net.K)) if tasks is None else list(tasks)
    comp = 0.0
    f = frac
    stuck = set()                     # tasks whose last closing failed: left alone from then on
    for rnd in range(max_rounds):
        s = net.snapshot()
        changed = False
        for t in tasks:
            if t in stuck:
                continue
            op = int(net.M[t].sum())
            k = int(round(f * op))
            if k < 1 or op - k < 1:
                continue
            imp = importance(net, t)
            imp[~net.M[t]] = float("inf")
            if frozen is not None:
                imp[frozen[t]] = float("inf")
            idx = torch.argsort(imp)[:k]
            idx = idx[torch.isfinite(imp[idx])]
            if len(idx):
                net.M[t, idx] = False
                changed = True
        if not changed:
            if f >= 0.04:
                f /= 2
                continue
            break
        o = fit(net, Y, lr=lr, max_steps=ft_steps, frozen=frozen, tasks=tasks, col_frozen=col_frozen)
        comp += o["compute"]
        if not o["done"]:
            # reopen the gates just closed for the tasks that are still wrong, and fine-tune once more
            okv = net.ok(Y)
            for t in tasks:
                if not bool(okv[t]):
                    net.M[t] = s[1][t]
                    stuck.add(t)
            o = fit(net, Y, lr=lr, max_steps=ft_steps, frozen=frozen, tasks=tasks, col_frozen=col_frozen)
            comp += o["compute"]
        if verbose:
            print(f"  round {rnd} f={f:.3f} open={float(net.M.sum(1).float().mean()):.2f} ok={o['done']}", flush=True)
        if not o["done"]:
            net.restore(s)
            f /= 2
            if f < 0.02:
                break
    return comp


def overlap(M, skill):
    m = M.cpu().numpy()
    K = m.shape[0]
    same, diff = [], []
    for i in range(K):
        for j in range(i + 1, K):
            u = (m[i] | m[j]).sum()
            if u:
                (same if skill[i] == skill[j] else diff).append((m[i] & m[j]).sum() / u)
    return float(np.mean(same)) if same else float("nan"), float(np.mean(diff)) if diff else float("nan")


def summary(net, Y, skill, comp, extra=None):
    ok = net.ok(Y)
    oc = net.M.sum(1).float()
    r = dict(kept=int(ok.sum()), H=net.H, open_mean=float(oc.mean()), open_share=float(oc.mean() / net.H), open_max=int(oc.max()),
             per_question=net.per_question(), train_compute=float(comp), live=int(net.M.any(0).sum()))
    r["ov_same"], r["ov_diff"] = overlap(net.M, skill)
    if extra:
        r.update(extra)
    return r


def method(name, Y, skill, H, seed, lr=0.03, lam=0.003, frac=0.2, rel=0.05, max_steps=6000, verbose=False):
    """'open': every gate open. 'pen': L1 on outgoing weights of right tasks, then harden and fine-tune.
    'prune': open training, then prune-retrain. 'pen+prune': both."""
    net = RNet(Y.shape[0], H, seed)
    comp = 0.0
    o = fit(net, Y, lr=lr, max_steps=max_steps)
    comp += o["compute"]
    ok_first = o["done"]
    if name in ("pen", "pen+prune") and ok_first:
        o2 = fit(net, Y, lr=lr, max_steps=1500, lam=lam, min_steps=1500)      # a fixed stretch of training with the cost on
        comp += o2["compute"]
        harden(net, rel)
        o3 = fit(net, Y, lr=0.02, max_steps=2000)
        comp += o3["compute"]
        if not o3["done"]:
            ok_first = False
    if name in ("prune", "pen+prune") and ok_first:
        comp += prune(net, Y, frac=frac, verbose=verbose)
    return net, summary(net, Y, skill, comp, dict(first_done=bool(o["done"])))
