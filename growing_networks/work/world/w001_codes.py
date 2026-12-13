"""w001: how should the state of the ball be shown to the network, and how should its answer be written?
Rungs: r1 = constant velocity, no bounce (the questions where the ball stays on the line); r2 = with bounce, no push;
r3 = with bounce and push. A random third of the (position, velocity) states is held back (every push of them).
"""
from h import *
from wlib import *

CONFIGS = {
    "in_thermo_out_thermo": ("thermo", "thermo"),
    "in_thermo_out_class": ("thermo", "class"),
    "in_thermo_out_number": ("thermo", "number"),
    "in_onehot_out_thermo": ("onehot", "thermo"),
    "in_number_out_thermo": ("number", "thermo"),
    "in_number_out_number": ("number", "number"),
}


def rung_questions(rung):
    if rung == 1: return [q for q in QUESTIONS if q[2] == 0 and no_bounce(q[0], q[1])]
    if rung == 2: return [q for q in QUESTIONS if q[2] == 0]
    return QUESTIONS


def fit_rung(qs, seed, code, out, held):
    tr, he = split_questions(qs, held)
    net, r = grow_fit(encode(tr, code), targets(tr), seed, out=out)
    return dict(fit=int(r["fit"]), hidden=r["hidden"], conns=r["conns"], steps=r["steps"],
                held=accuracy(net, encode(he, code), targets(he)), train=accuracy(net, encode(tr, code), targets(tr)))


def run_one(seed):
    held = split_states(seed)
    res = {}
    for arm, (code, out) in CONFIGS.items():
        res[arm] = {}
        for rung in (2, 3):
            r = fit_rung(rung_questions(rung), seed, code, out, held)
            for k, v in r.items(): res[arm][f"{k}_r{rung}"] = v
    # two positions one step apart, against position and velocity, on the questions where the earlier position exists
    q1 = [q for q in rung_questions(1) if 0 <= q[0] - q[1] <= P - 1]
    for arm, code in (("r1_thermo", "thermo"), ("r1_pair", "pair")):
        r = fit_rung(q1, seed, code, "thermo", held)
        res[arm] = {f"{k}_r1": v for k, v in r.items()}
    return res


def table(results):
    A = results["arms"]
    print(f"{'arm':<24}{'measure':<10}" + "median over seeds")
    for arm in A:
        print(arm, {m: round(med(v), 3) for m, v in A[arm].items() if not m.startswith("steps") and not m.startswith("train")})


EXP = dict(
    id="w001-state-and-answer-codes", representation="thermo/onehot/number inputs; class/thermo/number answers (see script)",
    question="How should a ball's position, velocity and push be shown to a small grown network, and how should its next position and velocity be written, so that it predicts the next state, including for states it was never shown?",
    hypothesis="An ordered code for the answer (one yes/no neuron per step between values, or one number) lets the network name next positions for states never shown; one neuron per value cannot, because its unseen values were never rewarded. Ordered input codes beat one-hot inputs. Writing the answer as one number per quantity (rounded) generalises best of all, because the next position is nearly position plus velocity; one number per quantity on the input side is too hard to fit. Reading velocity from two positions costs held-back accuracy, since the network must learn the subtraction.",
    prediction={"all": [
        {"measure": "held_r2", "arm": "in_thermo_out_thermo", "is": ">", "than_arm": "in_thermo_out_class", "times": 5.0},
        {"measure": "held_r2", "arm": "in_thermo_out_thermo", "is": ">", "than_arm": "in_onehot_out_thermo", "times": 1.0},
        {"measure": "fit_r2", "arm": "in_number_out_thermo", "is": "<=", "value": 0},
        {"measure": "held_r3", "arm": "in_thermo_out_thermo", "is": ">", "value": 0.6},
        {"measure": "fit_r3", "arm": "in_thermo_out_thermo", "is": ">=", "value": 1},
        {"measure": "held_r3", "arm": "in_thermo_out_number", "is": ">", "than_arm": "in_thermo_out_thermo", "times": 1.3},
        {"measure": "held_r1", "arm": "r1_pair", "is": "<", "than_arm": "r1_thermo", "times": 0.8},
    ]},
    arms={a: f"input code {c}, answer code {o}" for a, (c, o) in CONFIGS.items()} | {"r1_thermo": "rung 1 only, states whose earlier position exists: position and velocity, ordered", "r1_pair": "rung 1 only: the earlier and the present position, ordered (velocity must be read off)"},
    tasks=["r1 constant velocity", "r2 bounce", "r3 bounce and push"],
    budget={"max_steps": 20000, "max_hidden": 40, "weight_decay": 0.003, "optimiser": "Adam full batch lr 0.03", "held_back": "a random third of the 112 states, every push"},
    source="swarm/ROUND7.md default 6 (answers that may name unseen numbers use an order-carrying code); swarm/ROUND9.md default 1 (grow with weight decay, stop at first fit).",
    notes="Held-back accuracy counts a question right only if both next position and next velocity are exactly right. Settings tuned on seeds 100 to 102.")

if __name__ == "__main__":
    main(EXP, run_one, table)
