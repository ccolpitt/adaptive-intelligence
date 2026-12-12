"""Train the shared description network so that a task's description can be FOUND from a few answered questions
(first-order, in the way of CAVIA / first-order MAML). Own folder; uses descr.py.

Every outer step, each task's description starts at the shared start vector, is moved by `inner_steps` gradient steps on m random
questions of that task (network fixed); then the network and the start vector are moved by the error on ALL 8 questions of the task
with that description (the dependence of the description on the network is ignored). No description is stored per task.
"""
import numpy as np
from growing_networks.work.language.descr import X3, targets


def train_meta(net, tasks_idx, numbers, steps, rate=2.0, inner_steps=5, inner_rate=2.0, m=4, seed=0, start=None):
    r = np.random.default_rng(seed)
    d = net.d
    s0 = np.zeros(d) if start is None else np.array(start, float)
    nt = len(tasks_idx)
    Y = np.stack([targets(numbers[t]) for t in tasks_idx])                    # [nt, 8]
    for _ in range(steps):
        E = np.repeat(s0[None], nt, 0)
        rows = np.stack([r.choice(8, m, replace=False) for _ in range(nt)])   # [nt, m]
        for _ in range(inner_steps):
            xi = X3[rows].reshape(nt * m, 3)
            yi = np.take_along_axis(Y, rows, 1).reshape(-1)
            _, _, _, ge = net.grads(xi, np.repeat(E, m, 0), yi)
            # the loss is a mean over nt*m rows; rescale so each task moves by the sum over its own m rows / m
            E = E - inner_rate * ge.reshape(nt, m, d).sum(1) * nt
        loss, out, g, ge = net.grads(np.tile(X3, (nt, 1)), np.repeat(E, 8, 0), Y.reshape(-1))
        net.W1 -= rate * g["W1"]; net.b1 -= rate * g["b1"]; net.W2 -= rate * g["W2"]; net.b2 -= rate * g["b2"]
        s0 = s0 - rate * ge.sum(0)
    return s0
