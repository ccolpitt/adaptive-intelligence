"""chooser, round six. PRIVATE code (not network.py v0.3): choosing tasks needs open weights on one shared hidden
layer, which is simpler to write directly.

One network: 31 inputs (binary number representation, the ladder's slots) -> H tanh hidden neurons shared by every
task -> one answer-neuron group per task (each reads every hidden neuron and the task's own active inputs).
Cross-entropy on +-1 answers, Adam, all weights open. A choice = which task's questions the next training step
uses. A question is right when every answer neuron of the task has the right sign; a task is learned when every
question is right.

Work counted (multiply-adds): a forward pass of task t costs c_t = n_q * (a_t*H + H*O_t + a_t*O_t), a_t = inputs the
task uses. A training step costs 3 c_t; a step that finds the task already fully right does no update and costs c_t.
A test costs c_t. Every chooser is tested by a check of all tasks every CHECK steps (charged); the run stops when a
check shows every task right. The 'all tasks every step' arm costs 3*sum(c_t) per step.
"""
from __future__ import annotations
import sys
import numpy as np

sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/tasks")
from r3_climb import RUNGS, build_rung  # noqa: E402

ORDER = list(RUNGS)
_CACHE = {}


def data():
    if "d" not in _CACHE:
        _CACHE["d"] = {r: build_rung(r, "binary") for r in ORDER}
    return _CACHE["d"]


def sigf(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


class Net:
    def __init__(self, tasks, H, seed, lr=0.02):
        self.rng = np.random.default_rng(seed)
        self.tasks = list(tasks)
        D = data()
        self.D = {t: D[t] for t in self.tasks}
        self.nin = D[self.tasks[0]][0].shape[1]
        self.H = H
        self.lr = lr
        r = self.rng
        self.W = r.normal(0, 0.5, (self.nin, H)); self.b = np.zeros(H)
        self.V = {t: r.normal(0, 0.1, (H, self.D[t][1].shape[1])) for t in self.tasks}
        self.U = {t: r.normal(0, 0.1, (self.nin, self.D[t][1].shape[1])) * self.D[t][2][:, None] for t in self.tasks}
        self.c0 = {t: np.zeros(self.D[t][1].shape[1]) for t in self.tasks}
        self.mask = {t: self.D[t][2][:, None].astype(float) for t in self.tasks}
        self.a = {t: int(self.D[t][2].sum()) for t in self.tasks}
        self.nq = {t: len(self.D[t][0]) for t in self.tasks}
        self.opt = {}
        self.work = 0.0
        self.step_no = 0

    def cost_fwd(self, t):
        O = self.D[t][1].shape[1]
        return self.nq[t] * (self.a[t] * self.H + self.H * O + self.a[t] * O)

    def forward(self, t):
        X, Y, _ = self.D[t]
        h = np.tanh(X @ self.W + self.b)
        out = h @ self.V[t] + X @ self.U[t] + self.c0[t]
        wrong = int((((out > 0) != (Y > 0)).any(1)).sum())
        loss = float(np.logaddexp(0, -Y * out).sum()) / len(X)
        return h, out, wrong, loss

    def test(self, t):
        self.work += self.cost_fwd(t)
        _, _, w, l = self.forward(t)
        return w, l

    def _adam(self, key, p, g):
        m, v, c = self.opt.get(key, (np.zeros_like(p), np.zeros_like(p), 0))
        c += 1
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        self.opt[key] = (m, v, c)
        p -= self.lr * (m / (1 - 0.9 ** c)) / (np.sqrt(v / (1 - 0.999 ** c)) + 1e-8)

    def grads(self, t, h, out):
        X, Y, _ = self.D[t]
        d = -Y * sigf(-Y * out) / len(X)
        gV = h.T @ d; gU = (X.T @ d) * self.mask[t]; gc = d.sum(0)
        dh = (d @ self.V[t].T) * (1 - h * h)
        return gV, gU, gc, X.T @ dh, dh.sum(0)

    def train_step(self, t):
        """one step on task t; returns (wrong, loss) measured on the forward pass before the update"""
        h, out, wrong, loss = self.forward(t)
        if wrong == 0:
            self.work += self.cost_fwd(t)
            return wrong, loss
        self.work += 3 * self.cost_fwd(t)
        gV, gU, gc, gW, gb = self.grads(t, h, out)
        self._adam(("V", t), self.V[t], gV); self._adam(("U", t), self.U[t], gU)
        self._adam(("c", t), self.c0[t], gc); self._adam("W", self.W, gW); self._adam("b", self.b, gb)
        self.step_no += 1
        return wrong, loss

    def train_all(self):
        gW = 0; gb = 0; stats = {}
        for t in self.tasks:
            h, out, wrong, loss = self.forward(t)
            stats[t] = (wrong, loss)
            self.work += 3 * self.cost_fwd(t)
            if wrong:
                gV, gU, gc, gw, gbb = self.grads(t, h, out)
                self._adam(("V", t), self.V[t], gV); self._adam(("U", t), self.U[t], gU)
                self._adam(("c", t), self.c0[t], gc)
                gW = gW + gw; gb = gb + gbb
        if not isinstance(gW, int):
            self._adam("W", self.W, gW); self._adam("b", self.b, gb)
        self.step_no += 1
        return stats

    def add_neuron(self):
        r = self.rng
        self.W = np.hstack([self.W, r.normal(0, 0.5, (self.nin, 1))]); self.b = np.append(self.b, 0.0)
        for t in self.tasks:
            self.V[t] = np.vstack([self.V[t], np.zeros((1, self.V[t].shape[1]))])
        self.H += 1
        # shapes changed: drop optimiser state of the grown parameters
        self.opt = {k: v for k, v in self.opt.items() if not (k in ("W", "b") or (isinstance(k, tuple) and k[0] == "V"))}
