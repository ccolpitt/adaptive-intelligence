"""Task data for brackets (own copy of the layouts; the question lists come from growing_networks/work/tasks)."""
import sys
from pathlib import Path
from itertools import product
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "growing_networks/work/tasks"))
sys.path.insert(0, str(ROOT))
import bridge  # noqa: E402

# bridge input layout: a(3) op1(3) b(3) op2(3) c(3) shape(5) op3(3) d(2); 22 inputs
D = bridge.N_IN
GATE_OPS = [bridge.POS["op1"] + i for i in range(3)]
GATE_OPS2 = GATE_OPS + [bridge.POS["op2"] + i for i in range(3)]
GATE_SHAPE = GATE_OPS2 + [bridge.POS["shape"] + i for i in range(2)]
GATE_OPS3 = GATE_OPS2 + [bridge.POS["op3"] + i for i in range(3)]

OPS = bridge.OPS


def task(name):
    """Returns dict x,y (torch), items, op1, op2 arrays, gate cols (the 'known' gate inputs), nout."""
    if name == "calc":   # calculator a op b, a,b in 0..3, answers -3..9 (ladder v1 CALC_ALL); own one-hot layout in first 22 inputs
        items = [((a, o, b), OPS[o](a, b)) for a, o, b in product(range(4), range(3), range(4))]
        vals = list(range(-3, 10))
        x = np.zeros((len(items), 11))
        for i, ((a, o, b), _) in enumerate(items):
            x[i, a] = 1; x[i, 4 + o] = 1; x[i, 7 + b] = 1
        y = np.array([[1.0 if v == k else -1.0 for k in vals] for _, v in items])
        return dict(x=torch.tensor(x, dtype=torch.float32), y=torch.tensor(y, dtype=torch.float32), D=11,
                    gate=[4, 5, 6], nout=len(vals), op1=np.array([o for (_, o, _), _ in items]), op2=None)
    b = bridge.build(name)
    x = torch.tensor(b["x"], dtype=torch.float32)
    # use the bridge's global answer nodes (-4..?); drop never-used nodes to keep every arm equal
    y = torch.tensor(b["y"], dtype=torch.float32)
    used = (y > 0).any(0)
    y = y[:, used]
    items = b["items"]
    op1 = np.array([i["op1"] for i, _, _ in items])
    op2 = np.array([i["op2"] for i, _, _ in items]) if "op2" in items[0][0] else None
    gate = {"B1": GATE_OPS, "B2": GATE_OPS2, "B3": GATE_SHAPE, "B4": GATE_OPS3}[name]
    cols = (x.abs().sum(0) > 0)
    return dict(x=x, y=y, D=D, gate=gate, nout=y.shape[1], op1=op1, op2=op2, items=items)


def common(names):
    """Tasks with the SAME answer nodes (union of the answer values any of them uses). Returns {name: dict}."""
    ts = {n: task_full(n) for n in names}
    vals = sorted({v for t in ts.values() for v in t["vals"]})
    out = {}
    for n, t in ts.items():
        y = torch.full((len(t["x"]), len(vals)), -1.0)
        for j, v in enumerate(t["vals"]):
            y[:, vals.index(v)] = t["yfull"][:, j]
        out[n] = dict(t, y=y, nout=len(vals))
    return out


def task_full(name):
    """Like task() but also gives the answer value of each question and per-question operators."""
    t = task(name)
    items = bridge.build(name)["items"]
    ans = np.array([v for _, v, _ in items])
    vals = sorted(set(ans.tolist()))
    yfull = torch.tensor([[1.0 if v == k else -1.0 for k in vals] for v in ans])
    t = dict(t, vals=vals, yfull=yfull, ans=ans)
    return t
