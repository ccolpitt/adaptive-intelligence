"""growshared, version 'groups': one container of hidden neurons made of SHARED GROUPS. A group is a small network that starts at
`n0` neurons, is taught its tasks one after another with weights open (lessons only for old tasks of the SAME group found damaged),
and grows when learning stalls. A new task is first CHECKED against every group (one forward pass on `qcheck` of its questions;
the loss it already has there). If the lowest loss is below `thr` x ln 2 (ln 2 is the loss of a network that knows nothing) the task
joins that group; otherwise it starts a group of its own. A one-task group is exactly a separate network grown from small with a
warm-up; a hard on/off gate (neurons of a group are on only for questions of its tasks) means a question runs only its group's neurons.

Answer nodes (version 2, for the ladder): the bracket tasks B1..B4 share ONE answer group (one node per answer value, as in rounds
six to eight); every other task has its OWN answer nodes (as in deepladder's network). A group's head holds the nodes of every task
in it. A task's loss, tests and cost use only its own group of nodes. For the four bracket tasks this is the same computation as
version 1 (gg_v1.py), and a rerun reproduces rows_final_nested.json exactly.
Ledger as in gs.py: 3 x C x q per training step, C x q per test, check and warm-up and growth charged; C = hidden connections + the
task's own answer nodes x (neurons + 1)."""
import sys
sys.dont_write_bytecode = True
from gs import *
import math

HPGG = dict(HPG, thr=0.5, qcheck=32, lr_old=0.5, n_old=1, grow=8)
BR = ("B1", "B2", "B3", "B4")


def hk(t): return "B" if t["name"] in BR else t["name"]


def keys_of(t): return [(hk(t), int(c)) for c in t["ycols"].tolist()]


def hidden_conn(net):
    dc = int(net.colmask.sum()) if net.hp["fresh_cols"] else net.D; c = 0; N = 0
    for i, (W, b, _) in enumerate(net.blocks):
        n = W.shape[0]; c += n * (dc + (N if (net.hp["layer"] == "deep" and i > 0) else 0) + 1); N += n
    return c


def Ch(net, nk): return hidden_conn(net) + nk * (net.N + 1)


def view(t, keys):
    """The task as seen by a group whose answer nodes are `keys`: y over those nodes (-1 where the task has no node), idx = its own nodes."""
    pos = {k: i for i, k in enumerate(keys)}; yf = torch.full((len(t["y"]), len(keys)), -1.0)
    own = keys_of(t)
    for j, k in zip(t["ycols"].tolist(), own): yf[:, pos[k]] = t["y"][:, j]
    h = hk(t); idx = [i for i, k in enumerate(keys) if k[0] == h]
    return dict(t, y=yf, idx=idx)


def rightv(net, m):
    with torch.no_grad(): return ((net.forward(m["x"])[:, m["idx"]] > 0) == (m["y"][:, m["idx"]] > 0)).all(1).float().mean().item()


def lossv(net, parts):
    """Row-weighted mean over tasks of each task's mean cross-entropy over its own answer nodes (= the plain mean when the nodes are shared)."""
    if all(m["idx"] == parts[0][0]["idx"] for m, _, _ in parts):               # shared nodes: one plain mean over all rows (as in version 1)
        idx = parts[0][0]["idx"]; x = torch.cat([p[1] for p in parts]); y = torch.cat([p[2] for p in parts])
        return bce(net.forward(x)[:, idx] if len(idx) < net.nout else net.forward(x), y[:, idx] if len(idx) < net.nout else y)
    tot = 0; q = 0
    for m, x, y in parts:
        o = net.forward(x)[:, m["idx"]]; tot = tot + bce(o, y[:, m["idx"]]) * len(x); q += len(x)
    return tot / q


def learn_task(net, old, t, hp, bill, first):
    """Teach task t (already viewed on the group's nodes) to the group's network `net`; `old` = the group's earlier tasks (viewed)."""
    xn, yn = t["x"], t["y"]; qn = len(xn); n_before = net.N; nk = len(t["idx"])
    net.colmask = torch.maximum(net.colmask, (xn.std(0) > 0).float())
    (net.mark() if not first else None); net.opt(hp["lr"]); acc = {m["name"]: 0.0 for m in old}

    def t_old(names):
        c = 0
        for m in old:
            if m["name"] in names: acc[m["name"]] = rightv(net, m); c += Ch(net, len(m["idx"])) * len(m["x"])
        return c
    if old and hp["skip_learned"]:
        a0 = rightv(net, t); bill["test_new"] += Ch(net, nk) * qn
        if a0 == 1.0:
            bill["test_old"] += t_old({m["name"] for m in old})
            if all(v == 1.0 for v in acc.values()): return True, 0, 0
    if hp["warm"]:
        xw, yw = xn[:hp["qwarm"]], yn[:hp["qwarm"]]
        for _ in range(hp["warm"]):
            net.o.zero_grad(); lossv(net, [(t, xw, yw)]).backward(); net.o.step(); bill["warm"] += 3 * Ch(net, nk) * len(xw)
    lessons = list(old[-hp["n_old"]:]) if (hp["first_lessons"] and old) else []
    hist = []; ok = False; s = 0
    for s in range(1, hp["max_steps"] + 1):
        les = lessons if (s % hp.get("lesson_every", 1) == 0 or s <= 1) else []
        net.o.zero_grad(); lossv(net, [(t, xn, yn)] + [(m, m["x"], m["y"]) for m in les]).backward(); net.o.step()
        bill["train_new"] += 3 * Ch(net, nk) * qn; bill["train_old"] += sum(3 * Ch(net, len(m["idx"])) * len(m["x"]) for m in les)
        if s % hp["test_every"] == 0:
            a_new = rightv(net, t); bill["test_new"] += Ch(net, nk) * qn
            if old:
                bill["test_old"] += t_old({m["name"] for m in old})
                if a_new == 1.0 and all(v == 1.0 for v in acc.values()): ok = True; break
                lessons = [m for m in sorted(old, key=lambda m: acc[m["name"]])[:hp["n_old"]] if acc[m["name"]] < 1.0]
            elif a_new == 1.0: ok = True; break
            with torch.no_grad(): L = bce(net.forward(xn)[:, t["idx"]], yn[:, t["idx"]]).item()
            hist.append(L); w = max(1, hp["check"] // hp["test_every"])
            if a_new < 1.0 and len(hist) > w and L > hp["stall"] * hist[-1 - w]:
                k = max(hp["grow_min"], net.N // 2) if hp["grow"] == "half" else (hp["grow_join"] if (old and hp.get("grow_join")) else hp["grow"])
                net.add(k); net.opt(hp["lr"]); hist = []
    return ok, s, net.N - n_before


def set_keys(net, old_keys, new_keys):
    """Give the group's head the nodes `new_keys` (sorted), keeping the weights of the nodes it had."""
    pos = [new_keys.index(k) for k in old_keys]
    for bl in net.blocks:
        W = torch.zeros(len(new_keys), bl[2].shape[1]); W[pos] = bl[2].detach(); bl[2] = W
    b = torch.zeros(len(new_keys)); b[pos] = net.bo.detach(); net.bo = b; net.nout = len(new_keys); net.params()


def teach_groups(tasks, seed, hp=None, keep=False):
    """keep=True also returns the groups (networks and tasks)."""
    hp = dict(HPGG, **(hp or {}))
    D = tasks[0]["x"].shape[1]
    groups = []; stages = []; all_ok = True
    bill = dict(train_new=0, train_old=0, test_new=0, test_old=0, warm=0, prune_test=0)
    for i, t in enumerate(tasks):
        rec = dict(task=t["name"]); w0 = sum(bill.values()); b0 = dict(bill); best = None
        for gi, g in enumerate(groups):                       # the check: the loss the task already has in each group (forward pass only)
            q = hp["qcheck"]; x = t["x"][:q]; own = keys_of(t); have = [k for k in own if k in g["keys"]]
            if have:
                cj = [t["ycols"].tolist()[own.index(k)] for k in have]
                with torch.no_grad(): L = bce(g["net"].forward(x)[:, [g["keys"].index(k) for k in have]], t["y"][:q][:, cj]).item()
            else: L = math.log(2)
            nsame = sum(1 for k in g["keys"] if k[0] == hk(t))
            bill["test_new"] += Ch(g["net"], nsame) * len(x); rec.setdefault("check", {})[gi] = round(L, 3)
            if best is None or L < best[0]: best = (L, gi)
        if best is not None and best[0] < hp["thr"] * math.log(2): gi = best[1]
        else:
            keys = sorted(keys_of(t)); gi = len(groups); groups.append(dict(net=GNet(D, len(keys), hp, seed * 1000 + i), tasks=[], keys=keys))
        g = groups[gi]
        new_keys = sorted(set(g["keys"]) | set(keys_of(t)))
        if new_keys != g["keys"]: set_keys(g["net"], g["keys"], new_keys); g["keys"] = new_keys
        gt = [view(m, g["keys"]) for m in g["tasks"]]; gnew = view(t, g["keys"])
        ok, s, grown = learn_task(g["net"], gt, gnew, hp, bill, first=not g["tasks"])
        g["tasks"].append(t)
        rec.update(group=gi, new_group=len(g["tasks"]) == 1, steps=s, ok=ok, n=g["net"].N, grown=grown, compute=sum(bill.values()) - w0, bill={k: bill[k] - b0[k] for k in bill}); stages.append(rec)
        if not ok: all_ok = False; break
    final = {}
    for g in groups:
        for t in g["tasks"]: final[t["name"]] = rightv(g["net"], view(t, g["keys"]))
    return dict(stages=stages, all_ok=all_ok and len(final) == len(tasks) and all(v == 1.0 for v in final.values()), compute=sum(bill.values()), bill=bill,
                N=sum(g["net"].N for g in groups), groups=[[t["name"] for t in g["tasks"]] for g in groups], memory=sum(g["net"].C() for g in groups), steps=sum(s["steps"] for s in stages), kept=groups if keep else None)
