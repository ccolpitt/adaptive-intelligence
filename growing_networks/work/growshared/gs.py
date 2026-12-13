"""growshared (round ten): ONE shared network that starts small and grows as tasks arrive.

Network: hidden blocks of tanh neurons. Block 0 reads the input columns; with layer='flat' every block reads only the inputs,
with layer='deep' a block reads the inputs and every earlier hidden neuron (hidden reads hidden, as in the fixed network's
second layer). One common answer layer (nout nodes, one per answer value) reads every hidden neuron. Weights are always open.
Ledger (the same as unrelated/ul.py and decide's): a training step on q questions costs 3 x C x q, a test on q questions
C x q, C = connections used to answer one question (hidden weights + biases, answer weights + biases, for the columns that
are not constant on any task seen so far). The warm-up, growth, lessons and tests are all charged.

Per new task: (1) optional warm-up: `warm` steps on the first `qwarm` questions of the new task only; (2) training steps on the
new task plus lessons (old tasks found wrong at the last test; the worst `n_old`); (3) a test of the new task every `test_every`
steps, and of old tasks `old_tests` (all | when_new_right | never until new right); (4) when the new task's loss has not fallen
by `stall` over the last `check` steps and the task is not yet right, add `grow` neurons (or max(grow_min, n // 2) when
grow='half'); stop when the new task and all old tasks are fully right.
"""
import sys, json, os, time
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/copyadapt")
import numpy as np, torch
torch.set_num_threads(1)

HPG = dict(n0=16, lr=0.1, layer="flat", grow=4, grow_min=4, warm=10, qwarm=32, test_every=10, check=20, stall=0.9, n_old=2,
           old_tests="all", first_lessons=True, max_steps=4000, init_out=0.0, init_in=0.5, lr_old=None, skip_learned=True,
           gate=False, fresh_cols=True, q_lesson=None)


class GNet:
    def __init__(s, D, nout, hp, seed):
        s.D, s.nout, s.hp = D, nout, hp; s.g = torch.Generator().manual_seed(seed)
        s.blocks = []                                 # each: [W (n, nin_b), b (n)]
        s.Wo = torch.zeros(nout, 0); s.bo = torch.zeros(nout)
        s.colmask = torch.zeros(D)                    # columns that are not constant on a task seen so far (charged)
        s.add(hp["n0"], first=True)

    def r(s, *sh, sc): return torch.randn(*sh, generator=s.g) * sc

    @property
    def N(s): return sum(b[0].shape[0] for b in s.blocks)

    def add(s, k, first=False):
        hp = s.hp; N = s.N
        deep = hp["layer"] == "deep" and not first and N > 0
        if hp["layer"] == "flat" and s.blocks:       # grow the single layer: extend block 0
            W, b = s.blocks[0]
            s.blocks[0] = [torch.cat([W.detach(), s.r(k, s.D, sc=hp["init_in"])]), torch.cat([b.detach(), torch.zeros(k)])]
        else:
            nin = s.D + (N if deep else 0)
            s.blocks.append([s.r(k, nin, sc=hp["init_in"]), torch.zeros(k)])
        s.Wo = torch.cat([s.Wo.detach(), s.r(s.nout, k, sc=hp["init_out"] if not first else 0.3)], 1)
        s.params()

    def params(s):
        s.blocks = [[W.detach().clone().requires_grad_(True), b.detach().clone().requires_grad_(True)] for W, b in s.blocks]
        s.Wo = s.Wo.detach().clone().requires_grad_(True); s.bo = s.bo.detach().clone().requires_grad_(True)

    def opt(s, lr):
        ps = [p for bl in s.blocks for p in bl] + [s.Wo, s.bo]; s.o = torch.optim.Adam(ps, lr=lr)

    def forward(s, x):
        hs = []
        for W, b in s.blocks:
            inp = torch.cat([x] + hs, 1) if (s.hp["layer"] == "deep" and hs) else x
            hs.append(torch.tanh(inp @ W.T + b))
        return torch.cat(hs, 1) @ s.Wo.T + s.bo

    def C(s):
        dc = int(s.colmask.sum()) if s.hp["fresh_cols"] else s.D
        c = 0; N = 0
        for i, (W, b) in enumerate(s.blocks):
            n = W.shape[0]; nin = dc + (N if (s.hp["layer"] == "deep" and i > 0) else 0); c += n * (nin + 1); N += n
        return c + s.nout * (N + 1)


def right(net, x, y):
    with torch.no_grad(): return ((net.forward(x) > 0) == (y > 0)).all(1).float().mean().item()


def bce(o, y): return torch.nn.functional.binary_cross_entropy_with_logits(o, (y > 0).float())


def teach(tasks, seed, hp=None):
    """tasks: crun-style dicts (x full layout, y, ycols). Returns dict like ul.teach_sequence plus a split of the bill."""
    hp = dict(HPG, **(hp or {}))
    D = tasks[0]["x"].shape[1]; nout = tasks[0]["nout"] if "nout" in tasks[0] else tasks[0]["y"].shape[1]
    net = GNet(D, nout, hp, seed); stages = []; all_ok = True
    bill = dict(train_new=0, train_old=0, test_new=0, test_old=0, warm=0, grow_extra=0)
    for i, t in enumerate(tasks):
        old = tasks[:i]; xn, yn = t["x"], t["y"]; qn = len(xn); rec = dict(task=t["name"]); w0 = sum(bill.values()); b0 = dict(bill)
        sd = xn.std(0) > 0; net.colmask = torch.maximum(net.colmask, sd.float())
        n_before = net.N
        net.opt(hp["lr"]); acc = {}
        def t_old(names):
            c = 0
            for m in old:
                if m["name"] in names: acc[m["name"]] = right(net, m["x"], m["y"]); c += net.C() * len(m["x"])
            return c
        a0 = right(net, xn, yn); bill["test_new"] += net.C() * qn
        if i > 0 and hp["skip_learned"] and a0 == 1.0:
            bill["test_old"] += t_old({m["name"] for m in old})
            if all(v == 1.0 for v in acc.values()): rec.update(steps=0, ok=True, n=net.N); stages.append(rec); continue
        elif i > 0: acc = {m["name"]: 0.0 for m in old}                  # unknown: assumed damaged until the first test
        # warm-up on a few questions of the new task alone
        if hp["warm"] and i > 0 or (i == 0 and hp["warm"]):
            xw, yw = xn[:hp["qwarm"]], yn[:hp["qwarm"]]
            for _ in range(hp["warm"]):
                net.o.zero_grad(); bce(net.forward(xw), yw).backward(); net.o.step(); bill["warm"] += 3 * net.C() * len(xw)
        lessons = [m for m in old[-hp["n_old"]:]] if (hp["first_lessons"] and i > 0) else []
        hist = []; ok = False; s = 0
        for s in range(1, hp["max_steps"] + 1):
            if hp["q_lesson"]:
                idx = [torch.randperm(len(m["x"]), generator=net.g)[:hp["q_lesson"]] for m in lessons]
                x = torch.cat([xn] + [m["x"][ix] for m, ix in zip(lessons, idx)]); y = torch.cat([yn] + [m["y"][ix] for m, ix in zip(lessons, idx)])
            else:
                x = torch.cat([xn] + [m["x"] for m in lessons]); y = torch.cat([yn] + [m["y"] for m in lessons])
            net.o.zero_grad(); bce(net.forward(x), y).backward(); net.o.step()
            C = net.C(); bill["train_new"] += 3 * C * qn; bill["train_old"] += 3 * C * (len(x) - qn)
            if s % hp["test_every"] == 0:
                a_new = right(net, xn, yn); bill["test_new"] += C * qn
                if hp["old_tests"] == "all" or (hp["old_tests"] == "when_new_right" and a_new == 1.0):
                    bill["test_old"] += t_old({m["name"] for m in old})
                    if a_new == 1.0 and all(v == 1.0 for v in acc.values()): ok = True; break
                    lessons = [m for m in sorted(old, key=lambda m: acc[m["name"]])[:hp["n_old"]] if acc[m["name"]] < 1.0]
                elif a_new == 1.0 and not old: ok = True; break
                if a_new == 1.0 and hp["old_tests"] == "when_new_right" and all(v == 1.0 for v in acc.values()): ok = True; break
                if a_new < 1.0 or True:
                    with torch.no_grad(): L = bce(net.forward(xn), yn).item()
                    hist.append(L); w = max(1, hp["check"] // hp["test_every"])
                    if a_new < 1.0 and len(hist) > w and L > hp["stall"] * hist[-1 - w]:
                        k = max(hp["grow_min"], net.N // 2) if hp["grow"] == "half" else hp["grow"]
                        net.add(k); net.opt(hp["lr"]); hist = []
        rec.update(steps=s, ok=ok, n=net.N, grown=net.N - n_before, C=net.C(), q=qn, compute=sum(bill.values()) - w0, bill={k: bill[k] - b0[k] for k in bill}); stages.append(rec)
        if not ok: all_ok = False; break
    final = {t["name"]: right(net, t["x"], t["y"]) for t in tasks}
    comp = sum(bill.values())
    return dict(stages=stages, all_ok=all_ok and all(v == 1.0 for v in final.values()), compute=comp, bill=bill, N=net.N, memory=net.C(),
                steps=sum(s["steps"] for s in stages))
