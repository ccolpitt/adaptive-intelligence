"""b003c (control for b003; B1 answers shuffled): does the inner part get reused? Fixed size N, answer nodes shared by all tasks (union of values).
Arms (each for 'add' and 'gate'), 10 seeds (300-309):
  alone : train B2 (or B3) from random weights until every question right.
  after : first train B1 until learned; then train the union B1+B2 (mixed lessons) until every question of both is right.
          For B3: B1, then B1+B2, then B1+B2+B3.
Reports steps of the last stage, total steps, old tasks kept, and the ablation effect: zero each hidden neuron in turn,
rank by drop in accuracy on B1, zero the top-k (k = neurons with a B1 drop > 0, at most N/4), compare the target
task's drop with zeroing k random neurons.   Args: N target"""
import sys, json, os
import numpy as np
from data import *; from bnet import *
N = int(sys.argv[1]); target = sys.argv[2]
OUT = os.path.join(os.path.dirname(__file__), f"b003c_results_{target}_{N}.json")
chain = {"B2": ["B1", "B2"], "B3": ["B1", "B2", "B3"]}[target]
T = common(["B1", "B2", "B3"])
# CONTROL: the first lesson is B1 with its answers shuffled among the questions (same size, same inputs, nothing to reuse)
_perm = torch.randperm(len(T["B1"]["y"]), generator=torch.Generator().manual_seed(5))
T["B1"]["y"] = T["B1"]["y"][_perm]
res = {}
def cat(names):
    return torch.cat([T[n]["x"] for n in names]), torch.cat([T[n]["y"] for n in names])
for arm in ["add", "gate"]:
    rows = []
    for s in range(300, 310):
        n1, n2 = split(N)
        gate = GATE_SHAPE if arm == "gate" else None
        net = Net(D, T[target]["nout"], n1, n2, gate, seed=s)
        netA = Net(D, T[target]["nout"], n1, n2, gate, seed=s)
        stA, okA = fit(netA, T[target]["x"], T[target]["y"], lr=0.03, max_steps=8000)
        stages = []; allok = True
        for i, nm in enumerate(chain):
            x, y = cat(chain[: i + 1])
            st, ok = fit(net, x, y, lr=0.03, max_steps=8000)
            stages.append(st); allok &= ok
        abl = None
        if allok:
            xB1, yB1 = T["B1"]["x"], T["B1"]["y"]; xT, yT = T[target]["x"], T[target]["y"]
            drops = []
            for k in range(net.N):
                net.mask = torch.ones(net.N); net.mask[k] = 0
                drops.append(1 - accuracy(net, xB1, yB1))
            drops = np.array(drops)
            k = int(min(max((drops > 0).sum(), 1), net.N // 4))
            top = np.argsort(-drops)[:k]
            def tdrop(idx):
                net.mask = torch.ones(net.N); net.mask[list(idx)] = 0
                return 1 - accuracy(net, xT, yT)
            rng = np.random.default_rng(s)
            rnd = np.mean([tdrop(rng.choice(net.N, k, replace=False)) for _ in range(20)])
            abl = dict(k=k, n_dep=int((drops > 0).sum()), target_drop_top=tdrop(top), target_drop_random=float(rnd))
            net.mask = torch.ones(net.N)
        rows.append(dict(alone_steps=stA if okA else None, last_stage=stages[-1] if allok else None, stages=stages,
                         total=sum(stages) if allok else None, kept=allok, abl=abl))
    res[arm] = rows
    json.dump(res, open(OUT, "w"), indent=1)
    md = lambda v: float(np.median([r for r in v if r is not None])) if any(r is not None for r in v) else None
    print(target, N, arm, "alone learned", sum(r["alone_steps"] is not None for r in rows), "alone median steps", md([r["alone_steps"] for r in rows]),
          "| chain learned", sum(r["kept"] for r in rows), "last-stage median", md([r["last_stage"] for r in rows]), "total median", md([r["total"] for r in rows]),
          "| ablate top-k target drop", md([r["abl"]["target_drop_top"] for r in rows if r["abl"]]), "random", md([r["abl"]["target_drop_random"] for r in rows if r["abl"]]),
          "ndep", md([r["abl"]["n_dep"] for r in rows if r["abl"]]), flush=True)
