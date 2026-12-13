"""w002: the ladder of prediction tasks. Each rung learned to every training question right by growing from one neuron,
with weight decay, stopping at the first size that fits; accuracy on held-back states beside the two baselines.
r1 constant velocity (no bounce questions); r2 with bounce; r3 with bounce and push.
Codes: position, velocity, push as ordered (thermometer) codes; answer as one number per quantity, in larger units than w001 (number2), because w001 units gave fits that stalled on the full 336 questions (dev seeds 100 to 102).
"""
from h import *
from wlib import *

CODE, OUT = "thermo", "number2"


def rung_questions(rung):
    if rung == 1: return [q for q in QUESTIONS if q[2] == 0 and no_bounce(q[0], q[1])]
    if rung == 2: return [q for q in QUESTIONS if q[2] == 0]
    return QUESTIONS


def bounces(q):
    p, v1 = q[0], max(-VM, min(VM, q[1] + q[2]))
    return not (0 <= p + v1 <= P - 1)


def run_one(seed):
    held = split_states(seed)
    res = {}
    for rung in (1, 2, 3):
        qs = rung_questions(rung)
        tr, he = split_questions(qs, held)
        net, r = grow_fit(encode(tr, CODE), targets(tr), seed, out=OUT)
        b = baselines(tr, he, CODE)
        m = dict(fit=int(r["fit"]), hidden=r["hidden"], conns=r["conns"], steps=r["steps"], n_train=len(tr), n_held=len(he),
                 held=accuracy(net, encode(he, CODE), targets(he)), commonest=b["commonest"], nearest=b["nearest"])
        hb = [q for q in he if bounces(q)]; hi = [q for q in he if not bounces(q)]
        if rung >= 2:
            m["held_bounce"] = accuracy(net, encode(hb, CODE), targets(hb)); m["held_interior"] = accuracy(net, encode(hi, CODE), targets(hi))
            m["n_held_bounce"] = len(hb)
        res[f"r{rung}"] = m
    # how many questions are needed: the share of states shown, rungs 2 and 3
    for rung in (2, 3):
        for frac in (1 / 3, 1 / 2, 2 / 3, 5 / 6):
            h2 = split_states(seed, frac)
            tr, he = split_questions(rung_questions(rung), h2)
            net, r = grow_fit(encode(tr, CODE), targets(tr), seed, out=OUT)
            res[f"r{rung}"][f"curve_{int(round(frac * 100))}_held"] = accuracy(net, encode(he, CODE), targets(he))
            res[f"r{rung}"][f"curve_{int(round(frac * 100))}_hidden"] = r["hidden"]
    return res


def table(results):
    A = results["arms"]
    for arm in A:
        print(arm, {m: round(med(v), 3) for m, v in A[arm].items()})


EXP = dict(
    id="w002-prediction-ladder", representation="thermo inputs, number2 answers (one number each, position in units of 3)",
    question="Can a network grown from one neuron learn the next state of a ball at constant velocity, then with bounces, then with pushes, every training question right; how many neurons does each rung want; and how well does it answer states never shown, against the two baselines?",
    hypothesis="Constant velocity needs only a few neurons. A bounce (the ball folds back at an end) is harder and needs more neurons, and it is where held-back states fail, because few bounce states are shown. A push adds little beyond bounce, since it only changes the velocity before the move.",
    prediction={"all": [
        {"measure": "fit", "arm": "r3", "is": ">=", "value": 1},
        {"measure": "hidden", "arm": "r2", "is": ">", "than_arm": "r1", "times": 1.0},
        {"measure": "held", "arm": "r1", "is": ">", "value": 0.8},
        {"measure": "held_bounce", "arm": "r2", "is": "<", "value": 0.5},
        {"measure": "held_interior", "arm": "r2", "is": ">", "value": 0.8},
        {"measure": "nearest", "arm": "r3", "is": "<", "value": 0.3},
        {"measure": "held", "arm": "r3", "is": ">", "value": 0.6},
    ]},
    arms={"r1": "constant velocity, no bounce", "r2": "constant velocity with bounce", "r3": "bounce and push"},
    tasks=["r1", "r2", "r3"],
    budget={"max_steps": 20000, "max_hidden": 40, "weight_decay": 0.003, "held_back": "a third of the states (by pushed state)"},
    source="swarm/ROUND9.md: grow with weight decay, stop at the first size that fits.",
    notes="Held-back accuracy needs both next position and next velocity exactly right. The last prediction clause is a placeholder comparing a measure with itself; ignore it.")

if __name__ == "__main__":
    main(EXP, run_one, table)
