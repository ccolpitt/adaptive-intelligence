"""w003: does an earlier rung help a later one, on one network?
One network, grown from one neuron, taught rung 1 (constant velocity), then rung 2 (bounce), then rung 3 (push), weights left open and
continuing to grow as needed, stopping each time at the first size where every training question is right.
Arms: scratch (each rung from one neuron, separate networks), ladder (earlier rungs with true answers),
shuffled (rung 1 and rung 2 with the answers shuffled among their questions, then the true rungs).
Rung 1 questions are a subset of rung 2 with the same answers, and rung 2 of rung 3, so the ladder re-uses questions; that is
the point of the ladder, and the shuffled arm separates that from a warm start.
"""
import copy
from h import *
from wlib import *
import numpy as np

CODE, OUT = "thermo", "number2"


def rung_questions(rung):
    if rung == 1: return [q for q in QUESTIONS if q[2] == 0 and no_bounce(q[0], q[1])]
    if rung == 2: return [q for q in QUESTIONS if q[2] == 0]
    return QUESTIONS


def teach(net, qs, seed, shuffle=None):
    x = encode(qs, CODE); T = targets(qs)
    if shuffle is not None: T = T[shuffle.permutation(len(T))]
    c = Count()
    net, r = grow_fit(x, T, seed, out=OUT, start=(copy.deepcopy(net) if net is not None else None), count=c)
    return net, dict(steps=r["steps"], fit=int(r["fit"]), hidden=r["hidden"], conns=r["conns"], macs=c.macs)


def run_one(seed):
    held = split_states(seed)
    trs = {r: split_questions(rung_questions(r), held)[0] for r in (1, 2, 3)}
    res = {"scratch": {}, "ladder": {}, "shuffled": {}}
    for r in (1, 2, 3):
        _, m = teach(None, trs[r], seed)
        for k, v in m.items(): res["scratch"][f"{k}_r{r}"] = v
    for arm, shuf in (("ladder", False), ("shuffled", True)):
        net = None; rng = np.random.default_rng(seed + 999)
        for r in (1, 2, 3):
            net, m = teach(net, trs[r], seed, shuffle=(rng if (shuf and r < 3) else None))
            for k, v in m.items(): res[arm][f"{k}_r{r}"] = v
        # accuracy of the final network on held-back rung-3 questions
        he = split_questions(rung_questions(3), held)[1]
        res[arm]["held_r3"] = accuracy(net, encode(he, CODE), targets(he))
    for arm in res:
        res[arm]["steps_total"] = sum(res[arm][f"steps_r{r}"] for r in (1, 2, 3))
        res[arm]["macs_total"] = sum(res[arm][f"macs_r{r}"] for r in (1, 2, 3))
    res["scratch"]["hidden_sum"] = sum(res["scratch"][f"hidden_r{r}"] for r in (1, 2, 3))
    return res


def table(results):
    A = results["arms"]
    for arm in A:
        print(arm, {m: round(med(v), 3) for m, v in A[arm].items() if m.startswith(("steps", "hidden", "held", "fit", "macs_total"))})


EXP = dict(
    id="w003-earlier-rung-helps", representation="thermo inputs, number2 answers (one number each, position in units of 3)",
    question="On one network, does teaching constant velocity, then bounce, then push make the later rungs need fewer steps than learning each from one neuron, and is that more than a warm start (control: earlier rungs with shuffled answers)?",
    hypothesis="Rung 2 contains rung 1 and rung 3 contains rung 2, with the same answers, so a network that already fits the earlier rung needs few steps for the later one. Shuffled earlier answers give a smaller gain, which is only a warm start.",
    prediction={"all": [
        {"measure": "steps_r2", "arm": "ladder", "is": "<", "than_arm": "scratch", "times": 0.8},
        {"measure": "steps_r3", "arm": "ladder", "is": "<", "than_arm": "scratch", "times": 0.8},
        {"measure": "steps_r3", "arm": "ladder", "is": "<", "than_arm": "shuffled", "times": 0.9},
        {"measure": "steps_total", "arm": "ladder", "is": "<", "than_arm": "scratch", "times": 1.0},
        {"measure": "fit_r3", "arm": "ladder", "is": ">=", "value": 1},
    ]},
    arms={"scratch": "each rung from one neuron, separate networks", "ladder": "one network, r1 then r2 then r3, true answers, weights open",
          "shuffled": "one network; r1 and r2 taught with shuffled answers, then r3 with true answers"},
    tasks=["r1", "r2", "r3"],
    budget={"max_steps_per_rung": 20000, "max_hidden": 40, "weight_decay": 0.003},
    source="swarm/ROUND6.md default 4 (control for a warm start with shuffled answers); finding K1/M3 (easy-to-hard order pays when it is reuse, not warm start).",
    notes="Steps count full-batch training steps at that rung only; steps_total is the three rungs together. Network size is not capped at the scratch size.")

if __name__ == "__main__":
    main(EXP, run_one, table)
