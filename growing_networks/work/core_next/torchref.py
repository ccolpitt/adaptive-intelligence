"""An independent PyTorch (float64) re-implementation of the shared network's forward pass, written from the arrays of a Network
(weights, biases, gates, delays, per-node activation functions) and nothing else, plus the six optimisers written in numpy as
rules over the network's own gradients. Used by the registered experiments c001 (optimisers against torch.optim) and c002/c003.
"""
import numpy as np
import torch

ACT = {"tanh": torch.tanh, "sigmoid": torch.sigmoid, "relu": torch.relu, "identity": lambda z: z}
PSI = {"tanh": torch.tanh, "sigmoid": torch.sigmoid,
       "hard_signed": lambda s: (torch.abs(torch.tanh(s)) > 0.5).double() * torch.sign(s) + torch.tanh(s) - torch.tanh(s).detach()}


def torch_loss(net, W, B, G, xs, ys, mask, loss):
    """W, B, G are torch tensors shaped like net.weight, net.bias, net.gate_weight. Returns the same loss as net.loss_and_gradients."""
    xs, ys = torch.tensor(xs, dtype=torch.float64), torch.tensor(ys, dtype=torch.float64)
    mask = torch.tensor(mask)
    T, Q, _ = xs.shape
    N = net.n_nodes
    names = net.activation_of  # noqa: F841 (kept for readers)
    anames = net._act_names()
    ex = torch.tensor(net.exists)
    dl = torch.tensor(net.delay)
    ge = torch.tensor(net.gate_exists)
    acts = []
    for t in range(T):
        a = [None] * N
        col = 0
        for j in range(N):
            if net.kind[j] == "in":
                a[j] = xs[t, :, col]
                col += 1
                continue
            z = B[j] * torch.ones(Q, dtype=torch.float64)
            for i in range(N):
                if ex[i, j]:
                    d = int(dl[i, j])
                    if t - d >= 0:
                        z = z + W[i, j] * (a if d == 0 else acts[t - d])[i]
            v = ACT[anames[j]](z)
            if ge[:, j].any():
                s = torch.zeros(Q, dtype=torch.float64)
                for i in range(N):
                    if ge[i, j]:
                        s = s + G[i, j] * a[i]
                v = v * PSI[net.gate_name[j] or "tanh"](s)
            a[j] = v
        acts.append(a)
    out = torch.stack([torch.stack([acts[t][j] for j in range(N) if net.kind[j] == "out"], 1) for t in range(T)])   # T x Q x outputs
    m = mask[:, :, None].double()
    n_ans = max(int(mask.sum()), 1)
    if loss == "squared":
        return 0.5 * (((out - ys) ** 2) * m).sum() / n_ans
    s = torch.where(ys > 0, torch.ones_like(ys), -torch.ones_like(ys))
    return (torch.nn.functional.softplus(-s * out) * m).sum() / n_ans


def numpy_step(opt, state, g, p, w, b_arrays, t):
    """One step of an optimiser on a dict of numpy arrays (the network's own gradients g, current values w). Returns a dict of deltas.
    p: parameters (rate, b1, b2, eps, decay). state: dict updated in place. t: step number from 1."""
    r = p["rate"]
    out = {}
    for k in g:
        gk = g[k]
        if opt == "gradient_descent":
            out[k] = -r * gk
        elif opt == "momentum":
            m = state.setdefault(("m", k), np.zeros_like(gk))
            m *= p["b1"]
            m += gk
            out[k] = -r * m
        elif opt == "rmsprop":
            v = state.setdefault(("v", k), np.zeros_like(gk))
            v *= p["b2"]
            v += (1 - p["b2"]) * gk ** 2
            out[k] = -r * gk / (np.sqrt(v) + p["eps"])
        elif opt in ("adam", "adamw"):
            m = state.setdefault(("m", k), np.zeros_like(gk))
            v = state.setdefault(("v", k), np.zeros_like(gk))
            m *= p["b1"]
            m += (1 - p["b1"]) * gk
            v *= p["b2"]
            v += (1 - p["b2"]) * gk ** 2
            d = -r * (m / (1 - p["b1"] ** t)) / (np.sqrt(v / (1 - p["b2"] ** t)) + p["eps"])
            if opt == "adamw":
                d = d - r * p["decay"] * w[k]
            out[k] = d
        elif opt == "sign_descent":
            out[k] = -r * np.sign(gk)
    return out


PARAMS = {
    "gradient_descent": {"rate": 0.5}, "momentum": {"rate": 0.1, "b1": 0.9},
    "rmsprop": {"rate": 0.01, "b2": 0.99, "eps": 1e-8},
    "adam": {"rate": 0.01, "b1": 0.9, "b2": 0.999, "eps": 1e-8},
    "adamw": {"rate": 0.01, "b1": 0.9, "b2": 0.999, "eps": 1e-8, "decay": 0.05},
    "sign_descent": {"rate": 0.01},
}


def compare(net0, opt, xs, ys, mask, loss, steps=100):
    """Train a copy of net0 with the optimiser written as a rule over the network's own gradients (applied by change_all), and
    a torch version of the same network with torch.optim; return the largest weight/bias/gate difference and how far the weights moved."""
    p = PARAMS[opt]
    net = net0.copy()
    state = {}
    for t in range(1, steps + 1):
        _, gw, gb, gg = net.loss_and_gradients(xs, ys, mask, loss)
        d = numpy_step(opt, state, {"w": gw * net.exists, "b": gb * (np.array(net.kind) != "in"), "g": gg},
                       p, {"w": net.weight, "b": net.bias, "g": net.gate_weight}, None, t)
        net.change_all(d["w"], d["b"], d["g"])
    W = torch.tensor(net0.weight * net0.exists, dtype=torch.float64, requires_grad=True)
    B = torch.tensor(net0.bias, dtype=torch.float64, requires_grad=True)
    G = torch.tensor(net0.gate_weight * net0.gate_exists, dtype=torch.float64, requires_grad=True)
    params = [W, B, G]
    r = p["rate"]
    if opt == "gradient_descent":
        o = torch.optim.SGD(params, lr=r)
    elif opt == "momentum":
        o = torch.optim.SGD(params, lr=r, momentum=p["b1"])
    elif opt == "rmsprop":
        o = torch.optim.RMSprop(params, lr=r, alpha=p["b2"], eps=p["eps"])
    elif opt == "adam":
        o = torch.optim.Adam(params, lr=r, betas=(p["b1"], p["b2"]), eps=p["eps"])
    elif opt == "adamw":
        o = torch.optim.AdamW(params, lr=r, betas=(p["b1"], p["b2"]), eps=p["eps"], weight_decay=p["decay"])
    else:
        o = None
    ex, nonin, ge = torch.tensor(net0.exists), torch.tensor(np.array(net0.kind) != "in"), torch.tensor(net0.gate_exists)
    for _ in range(steps):
        L = torch_loss(net0, W, B, G, xs, ys, mask, loss)
        if o is not None:
            o.zero_grad()
        L.backward()
        if o is None:
            with torch.no_grad():
                for q in params:
                    if q.grad is None:
                        continue
                    q -= r * torch.sign(q.grad)
                    q.grad = None
        else:
            o.step()
    mv = lambda a, b: float(np.abs(a - b).max()) if a.size else 0.0
    diff = max(mv(net.weight * net.exists, W.detach().numpy() * net0.exists),
               mv(net.bias * (np.array(net0.kind) != "in"), B.detach().numpy() * (np.array(net0.kind) != "in")),
               mv(net.gate_weight * net.gate_exists, G.detach().numpy() * net0.gate_exists))
    moved = mv(net.weight * net.exists, net0.weight * net0.exists)
    return {"max_diff": diff, "moved": moved}
