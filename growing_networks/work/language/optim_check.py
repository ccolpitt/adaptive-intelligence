"""Run one optimiser strategy through the interpreter and through torch.optim from the same start; return the largest difference.
The start is whatever the strategy's own setup builds from the seed (read out with 0 steps), so both sides begin from identical numbers.
The loss is the interpreter's: half the squared difference between the network's outputs and the encoded answers, summed over outputs,
averaged over questions. The reference side uses float64 and writes the same network forward pass in torch ops.
"""
import sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.core import representations as R
from growing_networks.work.language import gnlang

HERE = Path(__file__).parent
ACT = {"tanh": torch.tanh, "sigmoid": torch.sigmoid, "relu": torch.relu, "identity": lambda z: z}


def flat_net(nd):
    """(connections in a fixed order, non-input nodes) from a network dict."""
    conns = sorted(nd["connections"], key=lambda c: (c["from"], c["to"]))
    nodes = [n for n in nd["nodes"] if n["kind"] != "in"]
    return conns, nodes


def torch_run(nd, x, y, opt, params, steps):
    conns, nodes = flat_net(nd)
    ids = [n["id"] for n in nd["nodes"]]
    kind = {n["id"]: n["kind"] for n in nd["nodes"]}
    w = torch.tensor([c["weight"] for c in conns], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([n["bias"] for n in nodes], dtype=torch.float64, requires_grad=True)
    bidx = {n["id"]: k for k, n in enumerate(nodes)}
    incoming = {i: [(k, c["from"]) for k, c in enumerate(conns) if c["to"] == i] for i in ids}
    ins = [i for i in ids if kind[i] == "in"]
    outs = [i for i in ids if kind[i] == "out"]
    X, Y = torch.tensor(x, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
    sq = nd["hidden_squash"], nd["output_squash"]

    def loss():
        a = {i: X[:, c] for c, i in enumerate(ins)}
        for i in ids:
            if kind[i] == "in":
                continue
            z = b[bidx[i]] + sum((w[k] * a[s] for k, s in incoming[i]), torch.zeros(X.shape[0], dtype=torch.float64))
            a[i] = ACT[sq[1] if kind[i] == "out" else sq[0]](z)
        out = torch.stack([a[i] for i in outs], 1)
        return 0.5 * ((out - Y) ** 2).sum() / X.shape[0]

    r = params["rate"]
    if opt == "gradient_descent":
        o = torch.optim.SGD([w, b], lr=r)
    elif opt == "momentum":
        o = torch.optim.SGD([w, b], lr=r, momentum=params["b1"])
    elif opt == "rmsprop":
        o = torch.optim.RMSprop([w, b], lr=r, alpha=params["b2"], eps=params["eps"])
    elif opt == "adam":
        o = torch.optim.Adam([w, b], lr=r, betas=(params["b1"], params["b2"]), eps=params["eps"])
    elif opt == "adamw":
        o = torch.optim.AdamW([w, b], lr=r, betas=(params["b1"], params["b2"]), eps=params["eps"], weight_decay=params["decay"])
    elif opt == "sign_descent":
        o = None    # torch.optim has no sign descent; the reference is a hand-written torch.sign step on autograd's gradient
    for _ in range(steps):
        L = loss()
        if o is not None:
            o.zero_grad()
        L.backward()
        if o is None:
            with torch.no_grad():
                for p in (w, b):
                    p -= r * torch.sign(p.grad)
                    p.grad = None
        else:
            o.step()
    return w.detach().numpy(), b.detach().numpy()


def compare(opt, task, seed, steps=100):
    s = gnlang.load(HERE / "strategies" / f"opt-{opt.replace('_', '-')}.json")
    rep = R.SIGNED
    start = gnlang.run(s, [task], rep, seed, {"steps": 0})["network"]
    res = gnlang.run(s, [task], rep, seed, {"steps": steps})
    x, y = rep.inputs(task), rep.targets(task)
    w, b = torch_run(start, x, y, opt, s["params"], steps)
    conns, nodes = flat_net(res["network"])
    wi = np.array([c["weight"] for c in conns])
    bi = np.array([n["bias"] for n in nodes])
    mv = lambda a, c: float(np.abs(a - c).max())
    w0 = np.array([c["weight"] for c in flat_net(start)[0]])
    return {"max_diff": max(mv(wi, w), mv(bi, b)), "moved": float(np.abs(wi - w0).max()),
            "n_params": len(wi) + len(bi)}


if __name__ == "__main__":
    from growing_networks.core import tasks
    for o in ["gradient_descent", "momentum", "rmsprop", "adam", "adamw", "sign_descent"]:
        print(o, compare(o, tasks.SAME, 0))
