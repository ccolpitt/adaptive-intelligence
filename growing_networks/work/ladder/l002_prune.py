"""l002: after the climb, cut every connection from an earlier hidden node into a task's answer nodes that the task
does not need, drop hidden nodes that nothing reads any more, and re-score all 16 tasks with the PROTECTED scorer
(growing_networks/core/evaluator.py, unchanged; reached through two small adapter classes below).

Hypothesis: the finished flat climb keeps all 16 tasks exact after the cut, with clearly fewer connections and
fewer multiply-adds per answer. Refuted if any task is no longer exact (the cut verifies every task, so this only
happens through a bug) or if connections fall by less than 10 per cent.
Rule of the cut, per task: candidates = every read of a hidden node by this task's answer nodes; sort by attribution,
smallest first; remove the first half; keep the cut if the task is still exactly right, else put back and halve the
batch; stop at a batch of 1 node / fewer than 2 per cent of reads. Frozen network, separate answer nodes: a cut for
one task cannot change another task.
Command: taskset -c 3 .venv/bin/python growing_networks/work/ladder/l002_prune.py [seeds...]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "core"))
sys.path.insert(0, str(HERE.parents[2]))
import lcore  # noqa: E402
from lcore import RUNGS  # noqa: E402
from growing_networks.core import evaluator  # noqa: E402
from growing_networks.core.tasks import Task  # noqa: E402


class Adapter:
    """presents one of our networks to the protected scorer"""
    def __init__(self, net):
        self.net = net
        self.rung = None

    def run(self, x, silence=()):
        _, out = self.net.forward(x, abl=list(silence) if silence else None)
        s, e = self.net.heads[self.rung]
        return out[:, s:e]


class Rep:
    key = "ladder-numeric"

    def __init__(self, net):
        self.net = net
        self.rung = None

    def inputs(self, task):
        return self.net.data[self.rung][0]

    def read(self, outputs):
        return [tuple(bool(v > 0) for v in row) for row in outputs]


def score_all(net):
    ad, rep = Adapter(net), Rep(net)
    res = {}
    for r in RUNGS:
        X, Y, _ = net.data[r]
        cases = tuple(((i,), tuple(bool(v > 0) for v in Y[i])) for i in range(len(X)))
        task = Task(f"ladder_{r}", 1, Y.shape[1], cases)
        ad.rung = rep.rung = r
        res[r] = evaluator.score(ad, task, rep)["score"]
    return res


def per_answer_cost(net):
    """mean over tasks of forward multiply-adds per question on the path to the task's answer nodes (nonzero sources)"""
    c = []
    for r in RUNGS:
        X = net.data[r][0]
        s, e = net.heads[r]
        Hh, _ = net.forward(X)
        nzx = (X != 0).sum(0).astype(float); nzh = (np.abs(Hh) > 1e-12).sum(0).astype(float)
        mho = net.Mho[:, s:e].sum(1)
        tot = float(((nzx @ net.Mih + nzh @ net.Mhh) * (mho > 0)).sum() + (nzh * mho).sum() + nzx @ net.Mio[:, s:e].sum(1))
        c.append(tot / len(X))
    return float(np.mean(c))


def cut_task(net, r):
    s, e = net.heads[r]
    att = net.attribution(r)
    cand = [h for h in range(net.H) if net.alive[h] and net.Mho[h, s:e].any()]
    cand.sort(key=lambda h: att[h])
    frac = 0.5
    while True:
        cand = [h for h in cand if net.Mho[h, s:e].any()]
        n = int(len(cand) * frac)
        if n < 1 or frac < 0.02:
            if cand and net.rung_ok(r).all():
                # try single removals for the lowest-attribution reads, one pass
                for h in cand[:3]:
                    net.Mho[h, s:e] = 0.0
                    if not net.rung_ok(r).all():
                        net.Mho[h, s:e] = 1.0
            break
        sel = cand[:n]
        saved = net.Mho[sel, s:e].copy()
        net.Mho[sel, s:e] = 0.0
        if net.rung_ok(r).all():
            continue
        net.Mho[sel, s:e] = saved
        frac /= 2


def drop_unread(net):
    changed = True
    dropped = 0
    while changed:
        changed = False
        for h in range(net.H - 1, -1, -1):
            if net.alive[h] and not net.Mho[h].any() and not net.Mhh[h].any():
                net.alive[h] = False
                net.Mih[:, h] = 0.0
                net.Mhh[:, h] = 0.0
                dropped += 1
                changed = True
    return dropped


def run(rep, seed, deep=False, until=None):
    rungs = RUNGS if until is None else RUNGS[:RUNGS.index(until) + 1]
    net, rows = lcore.climb(rep, seed, rungs=rungs, deep=deep)
    before = dict(hidden=int(net.alive.sum()), conn=net.n_conn(), memory=net.memory(), cost=per_answer_cost(net))
    if until is None:
        sc0 = score_all(net)
    for r in rungs:
        cut_task(net, r)
    dropped = drop_unread(net)
    after = dict(hidden=int(net.alive.sum()), conn=net.n_conn(), memory=net.memory(), cost=per_answer_cost(net))
    sc1 = score_all(net) if until is None else {}
    return dict(rep=rep, seed=seed, deep=deep, before=before, after=after, dropped=dropped,
                scores_before=sc0 if until is None else None, scores_after=sc1,
                all_exact_after=bool(all(v == 1.0 for v in sc1.values())) if sc1 else None)


if __name__ == "__main__":
    seeds = [int(a) for a in sys.argv[1:]] or [200, 201, 202]
    out = []
    for s in seeds:
        r = run("binary", s)
        out.append(r)
        print(s, r["before"], r["after"], "dropped", r["dropped"], "exact", r["all_exact_after"], flush=True)
        (HERE / "l002_results.json").write_text(json.dumps(out))
