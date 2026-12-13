"""w008: a constant pull to one side (gravity), as a new world for the same network.
The pull: every step, before the push, the velocity drops by 1 (toward position 0). Everything else (the speed limit, the bounce, the
channels) is unchanged and the network gets no node saying the pull exists, so it is a different world, not a different question.
Same questions (336), answers recomputed. A random third of the states is held back as in w002 (by the pushed state).
Arms: scratch (one neuron, the pulled world only), after_plain (the network that already fits the plain world, weights open, then the
pulled world), after_shuffled (a network that fitted the plain-world questions with shuffled answers, then the pulled world).
"""
import copy
from h import *
from wlib import *
import numpy as np

CODE, OUT = "thermo", "number2"


def step_g(p, v, a):
    v1 = max(-VM, min(VM, v + a - 1)); q = p + v1
    if q < 0: q, v1 = -q, -v1
    elif q > P - 1: q, v1 = 2 * (P - 1) - q, -v1
    return q, v1


def targets_g(qs):
    return np.array([step_g(*q) for q in qs])


def run_one(seed):
    held = split_states(seed)
    tr, he = split_questions(QUESTIONS, held)
    x, xh = encode(tr, CODE), encode(he, CODE)
    Tp, Tg, Tgh = targets(tr), targets_g(tr), targets_g(he)
    res = {}
    plain, rp = grow_fit(x, Tp, seed, out=OUT)
    rng = np.random.default_rng(seed + 31)
    shuf, rs = grow_fit(x, Tp[rng.permutation(len(Tp))], seed, out=OUT)
    for arm, start in (("scratch", None), ("after_plain", plain), ("after_shuffled", shuf)):
        c = Count()
        net, r = grow_fit(x, Tg, seed, out=OUT, start=(copy.deepcopy(start) if start is not None else None), count=c)
        res[arm] = dict(steps=r["steps"], fit=int(r["fit"]), hidden=r["hidden"], held=accuracy(net, xh, Tgh), macs=c.macs,
                        extra_hidden=r["hidden"] - (start.h if start is not None else 0))
    res["scratch"]["plain_hidden"] = rp["hidden"]; res["scratch"]["plain_steps"] = rp["steps"]
    res["scratch"]["hidden_over_plain"] = res["scratch"]["hidden"] - rp["hidden"]
    res["after_plain"]["zero_shot_on_pulled_world"] = accuracy(plain, xh, Tgh)
    return res


def table(results):
    for arm, ms in results["arms"].items():
        print(arm, {m: round(med(v), 3) for m, v in ms.items()})


EXP = dict(
    id="w008-gravity", representation="thermo inputs, number2 answers",
    question="With a constant pull added to the ball world (velocity drops by one each step, with no node telling the network), does a network need more neurons than for the plain world, and does a network that already fits the plain world get the pulled world in fewer steps than from one neuron, more than a network warmed up on shuffled plain-world answers?",
    hypothesis="The pull only shifts the velocity before the move, so the plain-world network already holds nearly everything and needs far fewer steps than from nothing, and fewer than a shuffled warm start gives. From one neuron, the pulled world needs more neurons than the plain world did (two development seeds, 100 and 101, showed 15.5 against 9.5), because the shift breaks the twin questions that let the plain world share structure.",
    prediction={"all": [
        {"measure": "fit", "arm": "scratch", "is": ">=", "value": 1},
        {"measure": "hidden_over_plain", "arm": "scratch", "is": ">", "value": 2},
        {"measure": "steps", "arm": "after_plain", "is": "<", "than_arm": "scratch", "times": 0.8},
        {"measure": "steps", "arm": "after_plain", "is": "<", "than_arm": "after_shuffled", "times": 0.9},
        {"measure": "zero_shot_on_pulled_world", "arm": "after_plain", "is": "<", "value": 0.2},
    ]},
    arms={"scratch": "pulled world from one neuron", "after_plain": "pulled world after the plain world on the same network, weights open",
          "after_shuffled": "pulled world after the plain-world questions with shuffled answers"},
    tasks=["gravity rung: 336 questions, pulled world"],
    budget={"max_steps": 20000, "max_hidden": 40, "weight_decay": 0.003},
    source="swarm/ROUND6.md default 4 (warm-start control)",
    notes="hidden_over_plain is the hidden neurons the pulled world needs from one neuron minus the hidden neurons the plain world needed on the same training questions and seed.")

if __name__ == "__main__":
    main(EXP, run_one, table)
