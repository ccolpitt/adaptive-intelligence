"""growshared, version 'groups': one container of hidden neurons made of SHARED GROUPS. A group is a small network that starts at
`n0` neurons, is taught its tasks one after another with weights open (lessons only for old tasks of the SAME group found damaged),
and grows when learning stalls. A new task is first CHECKED against every group (one forward pass on `qcheck` of its questions;
the loss it already has there). If the lowest loss is below `thr` x ln 2 (ln 2 is the loss of a network that knows nothing) the task
joins that group; otherwise it starts a group of its own. A one-task group is exactly a separate network grown from small with a
warm-up; a hard on/off gate (neurons of a group are on only for questions of its tasks) means a question runs only its group's neurons.
Ledger as in gs.py: 3 x C x q per training step, C x q per test, check and warm-up and growth charged."""
import sys
sys.dont_write_bytecode = True
from gs import *
import math

HPGG = dict(HPG, thr=0.5, qcheck=32, lr_old=0.5, n_old=1, grow=8)


def learn_task(net, old, t, hp, bill, first):
    """Teach task t to the group's network `net`; `old` = the group's earlier tasks. Returns (ok, steps, n_grown)."""
    xn, yn = t["x"], t["y"]; qn = len(xn); n_before = net.N
    net.colmask = torch.maximum(net.colmask, (xn.std(0) > 0).float())
    (net.mark() if not first else None); net.opt(hp["lr"]); acc = {m["name"]: 0.0 for m in old}

    def t_old(names):
        c = 0
        for m in old:
            if m["name"] in names: acc[m["name"]] = right(net, m["x"], m["y"]); c += net.C() * len(m["x"])
        return c
    if old and hp["skip_learned"]:
        a0 = right(net, xn, yn); bill["test_new"] += net.C() * qn
        if a0 == 1.0:
            bill["test_old"] += t_old({m["name"] for m in old})
            if all(v == 1.0 for v in acc.values()): return True, 0, 0
    if hp["warm"]:
        xw, yw = xn[:hp["qwarm"]], yn[:hp["qwarm"]]
        for _ in range(hp["warm"]):
            net.o.zero_grad(); bce(net.forward(xw), yw).backward(); net.o.step(); bill["warm"] += 3 * net.C() * len(xw)
    lessons = list(old[-hp["n_old"]:]) if (hp["first_lessons"] and old) else []
    hist = []; ok = False; s = 0
    for s in range(1, hp["max_steps"] + 1):
        x = torch.cat([xn] + [m["x"] for m in lessons]); y = torch.cat([yn] + [m["y"] for m in lessons])
        net.o.zero_grad(); bce(net.forward(x), y).backward(); net.o.step()
        C = net.C(); bill["train_new"] += 3 * C * qn; bill["train_old"] += 3 * C * (len(x) - qn)
        if s % hp["test_every"] == 0:
            a_new = right(net, xn, yn); bill["test_new"] += C * qn
            if old:
                bill["test_old"] += t_old({m["name"] for m in old})
                if a_new == 1.0 and all(v == 1.0 for v in acc.values()): ok = True; break
                lessons = [m for m in sorted(old, key=lambda m: acc[m["name"]])[:hp["n_old"]] if acc[m["name"]] < 1.0]
            elif a_new == 1.0: ok = True; break
            with torch.no_grad(): L = bce(net.forward(xn), yn).item()
            hist.append(L); w = max(1, hp["check"] // hp["test_every"])
            if a_new < 1.0 and len(hist) > w and L > hp["stall"] * hist[-1 - w]:
                k = max(hp["grow_min"], net.N // 2) if hp["grow"] == "half" else hp["grow"]
                net.add(k); net.opt(hp["lr"]); hist = []
    return ok, s, net.N - n_before


def view(t, cols):
    """The task as seen by a group whose answer nodes are `cols` (answer values, ascending)."""
    yw = t["y"].shape[1]; yf = torch.full((len(t["y"]), max(max(cols) + 1, yw)), -1.0); yf[:, :yw] = t["y"]
    return dict(t, y=yf[:, cols])


def teach_groups(tasks, seed, hp=None, keep=False):
    """keep=True also returns the groups (networks and tasks)."""
    hp = dict(HPGG, **(hp or {}))
    D = tasks[0]["x"].shape[1]
    groups = []; stages = []; all_ok = True; tasks0 = tasks
    bill = dict(train_new=0, train_old=0, test_new=0, test_old=0, warm=0, prune_test=0)
    for i, t in enumerate(tasks):
        rec = dict(task=t["name"]); w0 = sum(bill.values()); b0 = dict(bill); best = None
        for gi, g in enumerate(groups):                       # the check: the loss the task already has in each group (forward pass only)
            q = hp["qcheck"]; x = t["x"][:q]; yc = [c for c in g["cols"] if c in set(t["ycols"].tolist())]
            with torch.no_grad(): L = bce(g["net"].forward(x)[:, [g["cols"].index(c) for c in yc]], t["y"][:q][:, yc]).item() if yc else 9.0
            bill["test_new"] += g["net"].C() * len(x); rec.setdefault("check", {})[gi] = round(L, 3)
            if best is None or L < best[0]: best = (L, gi)
        if best is not None and best[0] < hp["thr"] * math.log(2): gi = best[1]
        else:
            cols = sorted(t["ycols"].tolist()); gi = len(groups); groups.append(dict(net=GNet(D, len(cols), hp, seed * 1000 + i), tasks=[], cols=cols))
        g = groups[gi]
        new_cols = sorted(set(t["ycols"].tolist()) - set(g["cols"]))
        if new_cols:                                                    # the group's answer nodes grow to cover this task's answers
            g["cols"] = sorted(g["cols"] + new_cols); old_cols = [c for c in g["cols"] if c not in new_cols]
            # (zero weights; positions are by ascending answer value, so rebuild the head in that order)
            net = g["net"]; pos = [g["cols"].index(c) for c in old_cols]
            for bl in net.blocks:
                W = torch.zeros(len(g["cols"]), bl[2].shape[1]); W[pos] = bl[2].detach(); bl[2] = W
            b = torch.zeros(len(g["cols"])); b[pos] = net.bo.detach(); net.bo = b; net.nout = len(g["cols"]); net.params()
        gt = [view(m, g["cols"]) for m in g["tasks"]]; gnew = view(t, g["cols"])
        ok, s, grown = learn_task(g["net"], gt, gnew, hp, bill, first=not g["tasks"])
        g["tasks"].append(t)
        rec.update(group=gi, new_group=len(g["tasks"]) == 1, steps=s, ok=ok, n=g["net"].N, grown=grown, compute=sum(bill.values()) - w0, bill={k: bill[k] - b0[k] for k in bill}); stages.append(rec)
        if not ok: all_ok = False; break
    final = {}
    for g in groups:
        for t in g["tasks"]: final[t["name"]] = right(g["net"], t["x"], view(t, g["cols"])["y"])
    return dict(stages=stages, all_ok=all_ok and len(final) == len(tasks) and all(v == 1.0 for v in final.values()), compute=sum(bill.values()), bill=bill,
                N=sum(g["net"].N for g in groups), groups=[[t["name"] for t in g["tasks"]] for g in groups], memory=sum(g["net"].C() for g in groups), steps=sum(s["steps"] for s in stages), kept=groups if keep else None)
