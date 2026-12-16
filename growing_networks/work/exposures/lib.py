"""Exposure-counting learners for tiny networks (20261216, agent `exposures`).

One network: direct connections input->answer plus one layer of tanh hidden neurons (the same network as
growing_networks/work/taskbank/measure.py). Answers are +1/-1 nodes; a question is right when every answer node has
the right sign.

EXPOSURE (how it is counted here): one showing of one question WITH ITS RIGHT ANSWER to the learner's update rule.
  - every pass that computes a loss or gradient/Jacobian over a set of questions counts one exposure per question in it;
  - the evaluator's own "are all questions right?" check is not counted (the learner never reads it), except for the
    arm 'only wrong questions', where choosing the wrong ones reads every answer each step, so that arm also reports
    `exp_incl_checks`.
Reported per run:
  showings   = exposures / number of questions   (mean showings of each question; for full-batch methods this is
               the number of passes)
  exp        = total exposures (showings of questions)
  flops      = estimated multiplications+additions (forward 2*W per question, gradient pass 6*W, Jacobian pass
               2*W*(1+n_answer_nodes)... see code), W = weights
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "growing_networks" / "work" / "taskbank"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import bank  # noqa: E402

torch.set_num_threads(1)
DT = torch.float64


# ------------------------------------------------------------------ data
def encode(name, code="ordered"):
    """Inputs coded as 'ordered' (bank default), 'onehot', or 'scalar' (one value per field in [-1, 1])."""
    sp = bank.REG[name]
    if code in ("ordered", "onehot"):
        x, y = bank.arrays(name, code)
    else:
        rows = []
        for ins, _ in sp.questions:
            r = []
            for v, (_, lo, hi) in zip(ins, sp.fields):
                r.append(1.0 if (hi == lo) else 2.0 * (v - lo) / (hi - lo) - 1.0)
            rows.append(r)
        x = np.array(rows, float)
        _, y = bank.arrays(name, "ordered")
    return torch.tensor(x, dtype=DT), torch.tensor(y, dtype=DT)


class Net:
    """Flat parameter vector theta: [skip (o*d), bo (o), w1 (h*d), b1 (h), wo (o*h)]."""

    def __init__(self, d, o, h):
        self.d, self.o, self.h = d, o, h
        self.sizes = [o * d, o, h * d, h, o * h]
        self.n = sum(self.sizes)

    def split(self, th):
        p, out = 0, []
        for s in self.sizes:
            out.append(th[p:p + s]); p += s
        d, o, h = self.d, self.o, self.h
        return out[0].reshape(o, d), out[1], out[2].reshape(h, d), out[3], out[4].reshape(o, h)

    def forward(self, th, x):
        sk, bo, w1, b1, wo = self.split(th)
        out = x @ sk.T + bo
        if self.h:
            out = out + torch.tanh(x @ w1.T + b1) @ wo.T
        return out

    def init(self, seed, scale=1.0):
        """Default = measure.py's: skip 0.3, w1 0.5, wo 0.3 (times `scale`)."""
        g = torch.Generator().manual_seed(seed)
        d, o, h = self.d, self.o, self.h
        sk = torch.randn(o, d, generator=g, dtype=DT) * 0.3 * scale
        w1 = torch.randn(h, d, generator=g, dtype=DT) * 0.5 * scale
        wo = torch.randn(o, h, generator=g, dtype=DT) * 0.3 * scale
        return torch.cat([sk.flatten(), torch.zeros(o, dtype=DT), w1.flatten(), torch.zeros(h, dtype=DT), wo.flatten()])


def all_right(net, th, x, y):
    with torch.no_grad():
        return bool(((net.forward(th, x) > 0) == (y > 0)).all())


def share_right(net, th, x, y):
    with torch.no_grad():
        return float(((net.forward(th, x) > 0) == (y > 0)).all(dim=1).double().mean())


def loss_fn(kind, out, y):
    if kind == "bce":
        return torch.nn.functional.binary_cross_entropy_with_logits(out, (y > 0).to(DT))
    if kind == "mse":
        return ((out - y) ** 2).mean()
    if kind == "hinge":      # squared hinge, margin 1
        return (torch.relu(1 - y * out) ** 2).mean()
    raise ValueError(kind)


def resid_fn(kind, out, y):
    if kind == "mse":
        return (out - y).reshape(-1)
    if kind == "hinge":
        return torch.relu(1 - y * out).reshape(-1)
    raise ValueError(kind)


def weights(net):
    return net.n


# ------------------------------------------------------------------ learners
def learn(name, hidden, seed, method="adam", lr=0.03, loss="bce", init_scale=1.0, code="ordered",
          max_showings=3000, check_every=1, train_idx=None, init="random", only_wrong=False,
          lm_iters=400, time_limit=60.0, th0=None, decay=0.0):
    """Train one network on task `name` until every TRAINING question is right.

    train_idx: indices of the questions shown (default all). Returns a dict (see module doc)."""
    x, y = encode(name, code)
    N = len(x)
    idx = torch.arange(N) if train_idx is None else torch.as_tensor(train_idx)
    xt, yt = x[idx], y[idx]
    Nt = len(idx)
    d, o = x.shape[1], y.shape[1]
    net = Net(d, o, hidden)
    th = net.init(seed, init_scale) if th0 is None else th0.clone()
    W = net.n
    passes = 0           # full passes over the shown questions
    exp = 0              # questions shown with answers (training reads)
    exp_chk = 0
    flops = 0.0
    t0 = time.time()
    seen = torch.zeros(Nt)

    def fwd_cost(n):
        return 2.0 * W * n

    def done():
        return all_right(net, th, xt, yt)

    def result(ok):
        return {"ok": bool(ok), "exp": int(exp), "exp_incl_checks": int(exp + exp_chk),
                "showings": float(exp) / Nt, "max_showings": float(seen.max()),
                "flops": flops, "hidden": hidden, "weights": W, "questions_shown": int(Nt),
                "train_right": share_right(net, th, xt, yt), "all_right": share_right(net, th, x, y),
                "secs": time.time() - t0, "th": th}

    if init == "lined":
        th, c = lined_up_init(net, th, xt, yt, loss)
        exp += c * Nt; seen += c; flops += c * 6.0 * W * Nt
    if done():
        return result(True)

    if method == "adam":
        th = th.clone().requires_grad_(True)
        opt = torch.optim.Adam([th], lr=lr)
        for step in range(1, max_showings + 1):
            if only_wrong:
                with torch.no_grad():
                    wrong = ~((net.forward(th, xt) > 0) == (yt > 0)).all(dim=1)
                exp_chk += Nt; flops += fwd_cost(Nt)
                sel = wrong.nonzero().flatten()
                if len(sel) == 0:
                    break
                xs, ys = xt[sel], yt[sel]
                seen[sel] += 1
            else:
                xs, ys = xt, yt
                seen += 1
            opt.zero_grad()
            l = loss_fn(loss, net.forward(th, xs), ys)
            l.backward()
            opt.step()
            exp += len(xs); flops += 6.0 * W * len(xs)
            if step % check_every == 0:
                with torch.no_grad():
                    if done_t(net, th, xt, yt):
                        return _fin(result, th)
            if time.time() - t0 > time_limit:
                break
        return _fin(result, th, False)

    if method == "gdls":    # plain gradient steps with a backtracking search along the step
        step_size = lr
        for it in range(max_showings):
            th = th.detach().requires_grad_(True)
            l = loss_fn(loss, net.forward(th, xt), yt)
            g, = torch.autograd.grad(l, th)
            exp += Nt; seen += 1; flops += 6.0 * W * Nt
            base = float(l)
            step_size *= 2.0
            while True:
                cand = (th - step_size * g).detach()
                with torch.no_grad():
                    l2 = float(loss_fn(loss, net.forward(cand, xt), yt))
                exp += Nt; seen += 1; flops += fwd_cost(Nt)
                if l2 < base - 1e-4 * step_size * float(g @ g) or step_size < 1e-8:
                    break
                step_size *= 0.5
                if exp / Nt > max_showings:
                    break
            th = cand
            if done():
                return _fin(result, th)
            if exp / Nt > max_showings or time.time() - t0 > time_limit:
                break
        return _fin(result, th, False)

    if method == "lbfgs":
        th = th.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([th], lr=1.0, max_iter=1, history_size=20, line_search_fn="strong_wolfe")
        calls = [0]

        def closure():
            opt.zero_grad()
            l = loss_fn(loss, net.forward(th, xt), yt)
            l.backward()
            calls[0] += 1
            return l
        while calls[0] < max_showings:
            before = calls[0]
            opt.step(closure)
            k = calls[0] - before
            exp += k * Nt; seen += k; flops += k * 6.0 * W * Nt
            if done_t(net, th, xt, yt):
                return _fin(result, th)
            if time.time() - t0 > time_limit:
                break
        return _fin(result, th, False)

    if method == "lm":    # Levenberg-Marquardt (Gauss-Newton with damping): uses curvature of the squared residuals
        assert loss in ("mse", "hinge")
        lam = 1.0
        th = th.detach()
        f = lambda t: (resid_fn(loss, net.forward(t, xt), yt) if decay == 0 else
                       torch.cat([resid_fn(loss, net.forward(t, xt), yt), (decay * Nt) ** 0.5 * t]))
        for it in range(lm_iters):
            J = torch.autograd.functional.jacobian(f, th, vectorize=True)
            r = f(th)
            exp += Nt; seen += 1
            flops += 2.0 * W * Nt * (1 + o) + W ** 3 / 3.0 + W * W * Nt * o
            base = float(r @ r)
            A = J.T @ J
            gv = J.T @ r
            while True:
                try:
                    delta = torch.linalg.solve(A + lam * torch.eye(W, dtype=DT), -gv)
                except Exception:
                    lam *= 10; continue
                cand = th + delta
                with torch.no_grad():
                    r2 = f(cand)
                exp += Nt; seen += 1; flops += fwd_cost(Nt) + W ** 3 / 3.0
                if float(r2 @ r2) < base:
                    th = cand; lam = max(lam / 3.0, 1e-9)
                    break
                lam *= 4.0
                if lam > 1e12 or exp / Nt > max_showings:
                    break
            if done():
                return _fin(result, th)
            if lam > 1e12 or exp / Nt > max_showings or time.time() - t0 > time_limit:
                break
        return _fin(result, th, False)
    raise ValueError(method)


def done_t(net, th, x, y):
    with torch.no_grad():
        return bool(((net.forward(th.detach(), x) > 0) == (y > 0)).all())


def _fin(result, th, ok=None):
    r = result(True if ok is None else ok)
    return r


def lined_up_init(net, th, x, y, loss, cand_steps=40, cand_lr=0.05):
    """Start the hidden neurons lined up with the error that remains (finding O2): first fit the direct connections
    with a few plain steps, then train each hidden neuron's incoming weights to maximise |correlation| between its
    output and the remaining error. Returns (theta, passes used)."""
    passes = 0
    d, o, h = net.d, net.o, net.h
    if h == 0:
        return th, 0
    # least-squares fit of skip layer to the +-1 answers (one solve = one pass)
    X1 = torch.cat([x, torch.ones(len(x), 1, dtype=DT)], 1)
    sol = torch.linalg.lstsq(X1, y, driver="gelsd").solution          # (d+1, o)
    passes += 1
    sk, bo, w1, b1, wo = [t.clone() for t in net.split(th)]
    sk = sol[:d].T.clone(); bo = sol[d].clone()
    err = y - (x @ sk.T + bo)                          # remaining error
    for j in range(h):
        w = (w1[j] + 0.0).clone().requires_grad_(True)
        b = b1[j].clone().requires_grad_(True)
        opt = torch.optim.Adam([w, b], lr=cand_lr)
        for _ in range(cand_steps):
            opt.zero_grad()
            a = torch.tanh(x @ w + b)
            a = a - a.mean()
            e = err - err.mean(0)
            c = (a[:, None] * e).sum(0) / (a.norm() * e.norm(dim=0) + 1e-9)
            (-(c.abs().sum())).backward()
            opt.step()
            passes += 1
        w1[j] = w.detach(); b1[j] = b.detach()
        a = torch.tanh(x @ w1[j] + b1[j])
        # output weight by least squares on the remaining error, then take it off the error
        coef = (a[:, None] * err).sum(0) / (a @ a + 1e-6)
        wo[:, j] = coef
        err = err - a[:, None] * coef[None, :]
        passes += 1
    th2 = torch.cat([sk.flatten(), bo, w1.flatten(), b1, wo.flatten()]).detach()
    return th2, passes


def elm(name, hidden, seed, code="ordered", scale=1.0, random_bias=False):
    """Random hidden neurons, then ONE least-squares solve for the answer layer (two passes). Reports exposures
    and the hidden size it needed; used only to show what a much larger network buys."""
    x, y = encode(name, code)
    N = len(x)
    d, o = x.shape[1], y.shape[1]
    net = Net(d, o, hidden)
    th = net.init(seed, scale * 2.0)
    sk, bo, w1, b1, wo = net.split(th)
    if random_bias:      # zero biases make every hidden feature an odd function of the input, so even tasks (same, parity) cannot be fitted
        g = torch.Generator().manual_seed(seed + 7)
        b1 = torch.randn(hidden, generator=g, dtype=DT)
    H = torch.cat([x, torch.tanh(x @ w1.T + b1), torch.ones(N, 1, dtype=DT)], 1)
    sol = torch.linalg.lstsq(H, y, driver="gelsd").solution
    out = H @ sol
    ok = bool(((out > 0) == (y > 0)).all())
    return {"ok": ok, "exp": N, "showings": 1.0, "hidden": hidden, "weights": d * hidden + hidden + o * (d + hidden + 1),
            "all_right": float(((out > 0) == (y > 0)).all(1).double().mean())}
