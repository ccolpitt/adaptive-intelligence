"""(sc2: sc.py plus pool_q) scaling (round eight): an instrumented version of unrelated's learner (ul.teach_sequence) with switches for cheaper
tests, cheaper lessons and less damage. With default switches it spends exactly what ul.teach_sequence spends.
Ledger as before: one question costs C multiply-adds, a training step on q questions 3*C*q, a test on q questions C*q.
Extra costs of the switches (importance estimates, penalties) are counted in `extra`."""
import sys, copy
from pathlib import Path
MYDIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MYDIR.parent / "unrelated"))
from ul import *          # also brings numpy as np, torch, Net, split, family, alone, right, loss_of, make_net
import json, os

BCE = torch.nn.functional.binary_cross_entropy_with_logits


class ReluNet(Net):
    def hidden(self, x):
        hs = []
        if self.n1: hs.append(torch.relu(x @ self.W1.T + self.b1))
        if self.n2: hs.append(torch.relu(torch.cat([x] + hs, 1) @ self.W2.T + self.b2))
        return torch.cat(hs, 1) * self.mask


def new_net(D, nout, N, seed, act="tanh"):
    n1, n2 = split(N)
    return (ReluNet if act == "relu" else Net)(D, nout, n1, n2, None, seed=seed)


def alone_steps(t, N, seed, lr, act="tanh", cap=4000, check=10):
    """steps the new task alone needs on a fresh network of the same size and same input (all columns). Not charged."""
    x, y = t["x"], t["y"]; net = new_net(x.shape[1], y.shape[1], N, seed + 999, act); opt = torch.optim.Adam(net.parameters(), lr=lr); tg = (y > 0).float()
    for s in range(1, cap + 1):
        opt.zero_grad(); BCE(net(x), tg).backward(); opt.step()
        if s % check == 0 and right(net, x, y) == 1.0: return s
    return cap


def fisher(net, x, y):
    """empirical Fisher: mean over questions of squared per-question gradient, per parameter. Cost ~ one pass of 3*C*q."""
    ps = list(net.parameters()); acc = [torch.zeros_like(p) for p in ps]; tg = (y > 0).float()
    for i in range(len(x)):
        g = torch.autograd.grad(BCE(net(x[i:i + 1]), tg[i:i + 1]), ps)
        for a, gi in zip(acc, g): a += gi ** 2
    return [a / len(x) for a in acc]


def teach2(tasks, N, seed, lr=0.03, max_steps=4000, test_every=10, n_old=2, lazy=True, init_lessons=True,
           test_frac=1.0, test_k=None,           # tests: fraction of an old task's questions; at most k old tasks per test (rotating, slipped first)
           lesson_frac=1.0, lesson_wrong=False,  # lessons: fraction of an old task's questions; only those it got wrong at its last full test
           pool_q=0,                              # lessons: every step a fresh random sample of pool_q questions from ALL old tasks together (constant lesson size)
           act="tanh", anchor=0.0, lr_k=0.0,     # damage: EWC-style penalty strength; step-size reduction strength by importance
           alone_probe=True, rng_seed=0):
    D = tasks[0]["x"].shape[1]; nout = tasks[0]["nout"]
    net = new_net(D, nout, N, seed, act); C = net.connections(); stages = []; rng = np.random.default_rng(rng_seed + seed)
    ps = list(net.parameters()); F = None; ref = None; all_ok = True; slips_by_task = {}
    lastwrong = {}   # task -> bool tensor of wrong questions from last FULL test
    for i, t in enumerate(tasks):
        old = tasks[:i]; xn, yn = t["x"], t["y"]; qn = len(xn); rec = dict(task=t["name"])
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        acc = {m["name"]: right(net, m["x"], m["y"]) for m in old}; test = qn * C + sum(len(m["x"]) * C for m in old)
        for m in old:
            with torch.no_grad(): lastwrong[m["name"]] = ((net(m["x"]) > 0) != (m["y"] > 0)).any(1)
        train_new = train_old = extra = 0; slips = 0; tests = 1; ok = False; s = 0; first_new = None; last_tested = {m["name"]: 0 for m in old}
        a0 = right(net, xn, yn)
        if a0 == 1.0 and all(v == 1.0 for v in acc.values()):
            ok = True
        else:
            lessons = list(old[-n_old:]) if init_lessons else []
            if pool_q and old: allx = torch.cat([m["x"] for m in old]); ally = torch.cat([m["y"] for m in old])
            for s in range(1, max_steps + 1):
                parts_x = [xn]; parts_y = [yn]
                if pool_q and old:
                    idx = torch.tensor(rng.choice(len(allx), min(pool_q, len(allx)), replace=False)); parts_x.append(allx[idx]); parts_y.append(ally[idx]); lessons = []
                for m in lessons:
                    qm = len(m["x"])
                    if lesson_wrong and m["name"] in lastwrong and lastwrong[m["name"]].any():
                        idx = torch.where(lastwrong[m["name"]])[0]
                    elif lesson_frac < 1.0:
                        idx = torch.tensor(rng.choice(qm, max(1, int(round(lesson_frac * qm))), replace=False))
                    else: idx = None
                    parts_x.append(m["x"] if idx is None else m["x"][idx]); parts_y.append(m["y"] if idx is None else m["y"][idx])
                x = torch.cat(parts_x); y = torch.cat(parts_y)
                prev = [p.detach().clone() for p in ps] if lr_k and F is not None else None
                opt.zero_grad(); loss = BCE(net(x), (y > 0).float())
                if anchor and F is not None:
                    loss = loss + anchor * sum((f * (p - r) ** 2).sum() for f, p, r in zip(F, ps, ref)); extra += 2 * C
                loss.backward(); opt.step()
                if prev is not None:
                    with torch.no_grad():
                        for p, p0, f in zip(ps, prev, F): p.copy_(p0 + (p - p0) / (1.0 + lr_k * f))
                    extra += 2 * C
                train_new += 3 * C * qn; train_old += 3 * C * (len(x) - qn)
                if s % test_every == 0:
                    a_new = right(net, xn, yn); test += C * qn
                    if a_new == 1.0 and first_new is None: first_new = s
                    # which old tasks to test
                    if test_k is None or test_k >= len(old): chosen = list(old)
                    else:
                        slipped = [m for m in old if acc[m["name"]] < 1.0]
                        rest = sorted([m for m in old if acc[m["name"]] >= 1.0], key=lambda m: last_tested[m["name"]])
                        chosen = (slipped + rest)[:max(test_k, len(slipped))]
                    for m in chosen:
                        qm = len(m["x"]); last_tested[m["name"]] = s
                        if test_frac < 1.0:
                            idx = torch.tensor(rng.choice(qm, max(1, int(round(test_frac * qm))), replace=False)); xs, ys = m["x"][idx], m["y"][idx]
                        else: xs, ys = m["x"], m["y"]
                        with torch.no_grad(): wr = ((net(xs) > 0) != (ys > 0)).any(1)
                        a = 1.0 - wr.float().mean().item(); test += C * len(xs)
                        if test_frac >= 1.0: lastwrong[m["name"]] = wr
                        if acc[m["name"]] == 1.0 and a < 1.0: slips += 1; slips_by_task[m["name"]] = slips_by_task.get(m["name"], 0) + 1
                        acc[m["name"]] = a
                    tests += 1
                    if a_new == 1.0 and all(v == 1.0 for v in acc.values()):
                        # confirm everything with a full test if tests were partial
                        if test_frac < 1.0 or (test_k is not None and test_k < len(old)):
                            bad = False
                            for m in old:
                                with torch.no_grad(): wr = ((net(m["x"]) > 0) != (m["y"] > 0)).any(1)
                                test += C * len(m["x"]); lastwrong[m["name"]] = wr; a = 1.0 - wr.float().mean().item()
                                if a < 1.0: bad = True; acc[m["name"]] = a; slips += 1
                            if not bad: ok = True; break
                        else: ok = True; break
                    pool_ = sorted(old, key=lambda m: acc[m["name"]])[:n_old]
                    lessons = [] if (pool_q and old) else [m for m in pool_ if (acc[m["name"]] < 1.0 or not lazy)]
        # importance estimates for this task (needed for anchor / lr_k)
        if (anchor or lr_k) and ok:
            fi = fisher(net, xn, yn); extra += 3 * C * qn
            Fi = [f / (max(float(g.max()) for g in fi) + 1e-12) for f in fi]
            F = Fi if F is None else [torch.maximum(a, b) for a, b in zip(F, Fi)]
            ref = [p.detach().clone() for p in ps]
        rec.update(steps=s, ok=ok, train_new=train_new, train_old=train_old, test=test, extra=extra, slips=slips, first_new=first_new,
                   compute=train_new + train_old + test + extra)
        if alone_probe: rec["alone_steps"] = alone_steps(t, N, seed, lr, act)
        stages.append(rec)
        if not ok: all_ok = False; break
    final = {t["name"]: right(net, t["x"], t["y"]) for t in tasks}
    return dict(N=N, C=C, stages=stages, all_ok=all_ok and all(v == 1.0 for v in final.values()), final=final,
                compute=sum(s["compute"] for s in stages), steps=sum(s["steps"] for s in stages), slips=sum(s["slips"] for s in stages))


# ---------------------------------------------------------------- the separate bill on any seed (tuned sizes cached by unrelated)
UC = MYDIR.parent / "unrelated" / "cache"


def fam_setup(fam, n):
    ts = family(fam, n); byn = {t["name"]: t for t in ts}
    cfg = {k: (v["N"], v["lr"]) for k, v in json.load(open(UC / f"sep_{fam}.json")).items()}
    order = [p[0] for p in json.load(open(UC / f"ev_{fam}_{n}_easy_hard.json"))["rows"]["200"]["sep"]["per"]]
    sh = json.load(open(UC / f"sh_{fam}_{n}_easy_hard.json"))
    return byn, cfg, order, sh


_SEP = {}


def sep_bill_cached(fam, n, seed, byn, cfg, order):
    f = MYDIR / "sepcache.json"; key = f"{fam}|{n}|{seed}"
    if not _SEP and f.exists(): _SEP.update(json.load(open(f)))
    if key not in _SEP:
        r = [alone(byn[k], cfg[k][0], seed, lr=cfg[k][1]) for k in order]
        _SEP[key] = dict(compute=sum(x["compute"] for x in r), ok=all(x["ok"] for x in r), C=[x["C"] for x in r], steps=[x["steps"] for x in r], per=[x["compute"] for x in r])
        json.dump(_SEP, open(f, "w"))
    return _SEP[key]
