"""Round three helpers (growth). Own folder; core untouched.

An own error and own step rules, all applied through Network.change_all (operations 5-8),
so every rule is still a sequence of basic operations.

error modes (a choice about how the task is posed; the scorer is untouched):
  'sq'  half squared difference (as core): pull fades when the output is saturated and wrong
  'ce'  squared error with the output's own slope left out (cross-entropy-like): pull does not fade
step rules:
  'sgd'  same step for every connection
  'adam' each connection has its own step size (running mean and running size of its pull)
  'rms'  each connection's step divided by running size of its own pull
"""
import numpy as np
from lib import *
from ma2 import *   # noqa


def fwd_bwd(net, x, y, mode="sq", cols=None):
    """Returns error, g_w, g_b. Same as core error_and_slopes except for the output slope in mode 'ce'.
    cols: optional boolean mask over output columns that count (others contribute no error)."""
    out = net.run(x)
    act = net._act
    n_cases = act.shape[0]
    diff = out - y
    if cols is not None:
        diff = diff * cols
    error = float(0.5 * (diff ** 2).sum() / n_cases)
    d_act = np.zeros_like(act)
    out_pos = [j for j, k in enumerate(net.kind) if k == "out"]
    d_act[:, out_pos] = diff / n_cases
    w = net.weight * net.exists
    g_w = np.zeros_like(net.weight)
    g_b = np.zeros_like(net.bias)
    for j in range(net.n_nodes - 1, -1, -1):
        kind = net.kind[j]
        if kind == "in":
            continue
        if kind == "out" and mode == "ce":
            d_z = d_act[:, j]
        else:
            sl = SQUASH_SLOPE[net.hidden_squash if kind == "hid" else net.output_squash]
            d_z = d_act[:, j] * sl(act[:, j])
        g_b[j] = d_z.sum()
        g_w[:j, j] = act[:, :j].T @ d_z
        d_act[:, :j] += np.outer(d_z, w[:j, j])
    for i in out_pos:
        g_w[i, :] = 0.0
    return error, g_w, g_b


SQUASH_SLOPE = {"tanh": lambda a: 1.0 - a * a, "sigmoid": lambda a: a * (1.0 - a)}


class Stepper:
    """One step rule. state is per network shape; call reset when nodes are added."""
    def __init__(self, rule="sgd", rate=0.5, b1=0.9, b2=0.999, eps=1e-8):
        self.rule, self.rate, self.b1, self.b2, self.eps = rule, rate, b1, b2, eps
        self.reset()

    def reset(self):
        self.m = self.v = self.mb = self.vb = None
        self.t = 0

    def _fit(self, net):
        if self.m is None or self.m.shape != net.weight.shape:
            self.m = np.zeros_like(net.weight); self.v = np.zeros_like(net.weight)
            self.mb = np.zeros_like(net.bias); self.vb = np.zeros_like(net.bias)
            self.t = 0

    def step(self, net, gw, gb):
        if self.rule == "sgd":
            net.change_all(-self.rate * gw, -self.rate * gb)
            return
        self._fit(net)
        self.t += 1
        if self.rule == "adam":
            self.m = self.b1 * self.m + (1 - self.b1) * gw
            self.mb = self.b1 * self.mb + (1 - self.b1) * gb
            self.v = self.b2 * self.v + (1 - self.b2) * gw * gw
            self.vb = self.b2 * self.vb + (1 - self.b2) * gb * gb
            c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
            net.change_all(-self.rate * (self.m / c1) / (np.sqrt(self.v / c2) + self.eps),
                           -self.rate * (self.mb / c1) / (np.sqrt(self.vb / c2) + self.eps))
        elif self.rule == "rms":
            self.v = self.b2 * self.v + (1 - self.b2) * gw * gw
            self.vb = self.b2 * self.vb + (1 - self.b2) * gb * gb
            c2 = 1 - self.b2 ** self.t
            net.change_all(-self.rate * gw / (np.sqrt(self.v / c2) + self.eps),
                           -self.rate * gb / (np.sqrt(self.vb / c2) + self.eps))


def accuracy_cols(net, x, targets_sign):
    """Fraction right per output column; targets_sign (cases x cols) of +-1."""
    out = net.run(x)
    return ((out > 0) == (targets_sign > 0)).mean(0)


def restart_node(net, rng, scale=0.3):
    """Restart only one stuck node: a random hidden node gets fresh small random incoming strengths, bias 0,
    and fresh outgoing strengths to the outputs (operations 5/6 as a single change to each strength)."""
    hs = net.hidden_ids
    h = hs[int(rng.integers(len(hs)))]
    j = net.index(h)
    for s in range(net.n_nodes):
        if net.exists[s, j]:
            net.weight[s, j] = rng.normal(0, scale)
        if net.exists[j, s]:
            net.weight[j, s] = rng.normal(0, scale)
    net.bias[j] = 0.0


def fixed_train(net, x, y, mode="sq", rule="sgd", rate=0.5, max_steps=4000, cols=None, thr=0.0, stepper=None,
                restart_every=0, rng=None, led=None):
    """Train a fixed-shape network; returns steps to all-right (None if never). thr: 0 for signed, 0.5 for zero_one."""
    st = stepper or Stepper(rule, rate)
    want = (y > thr)
    for step in range(1, max_steps + 1):
        e, gw, gb = fwd_bwd(net, x, y, mode, cols)
        if led is not None:
            led[0] += x.shape[0] * net.n_connections      # every question put to the network costs one use of every connection
        out = net._act[:, [j for j, k in enumerate(net.kind) if k == "out"]]
        acc = ((out > thr) == want)
        if cols is not None:
            acc = acc[:, cols.astype(bool)]
        if acc.all():
            return step - 1
        st.step(net, gw, gb)
        if restart_every and step % restart_every == 0:
            restart_node(net, rng)
    acc = ((net.run(x) > thr) == want)
    return max_steps if acc.all() else None
