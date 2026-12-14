"""Task makers for the nohands program. Read-only imports of earlier agents' task code (bytecode writing is switched off)."""
import sys
sys.dont_write_bytecode = True
ROOT = "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work"
sys.path.insert(0, ROOT + "/open_weights"); sys.path.insert(0, ROOT + "/brackets")
import numpy as np, torch


def truth_tasks(family, n, seed):
    """J4's tasks: truth tables on 5 true/false inputs (+1/-1), one shared answer neuron. slot = position in the menu."""
    import ow
    rng = np.random.default_rng(seed); A = ow.make_tasks(family, n, rng)            # (n,32) 0/1
    X = torch.tensor(2 * ow.BITS - 1, dtype=torch.float32); out = []
    for i, a in enumerate(A):
        out.append(dict(name=f"tt{i}", slot=i, x=X, y=torch.tensor((2 * a - 1).reshape(-1, 1), dtype=torch.float32), cols=list(range(5))))
    return out, 5, 1


def bracket_tasks(names=("B1", "B2", "B3", "B4")):
    import data as bd
    ts = bd.common(list(names)); out = []
    for i, nm in enumerate(names):
        t = ts[nm]; x = t["x"]; cols = (x.std(0) > 0).nonzero().squeeze(1).tolist()
        out.append(dict(name=nm, slot=i, x=x, y=t["y"], cols=cols))
    return out, out[0]["x"].shape[1], out[0]["y"].shape[1]


def separate_view(t, D, nout):
    """Task t given to a separate network: only the question inputs it uses, its own answer nodes, no instruction."""
    cols = t["cols"]; used = (t["y"] > 0).any(0).nonzero().squeeze(1)
    return dict(name=t["name"], slot=0, x=t["x"][:, cols], y=t["y"][:, used], cols=list(range(len(cols)))), len(cols), len(used)
