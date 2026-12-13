"""w004: predicting several steps ahead by feeding the network's own answer back in.
The rung-3 network (thermo inputs, number answers) is taught a share of the states, then asked for k steps with a push chosen at
random at every step, from every one of the 112 starting states (3 push sequences each). A k-step answer is right only if the
position and velocity after step k are exactly the true ones. Reported: exact share at k = 1, 2, 3, 5, 8, split by whether the
path ran only over questions the network was taught (then it is exact) or touched one it was not.
Arms: the share of states taught: 67% (the default), 83%, and 100% (nothing held back).
"""
from h import *
from wlib import *
import numpy as np

CODE, OUT = "thermo", "number2"
KS = (1, 2, 3, 5, 8)


def rollouts(net, taught, seed, n_seq=3):
    rng = np.random.default_rng(seed + 4242)
    res = {k: [] for k in KS}; touched = {k: [] for k in KS}
    for (p0, v0) in STATES:
        for _ in range(n_seq):
            acts = [int(rng.integers(3)) - 1 for _ in range(max(KS))]
            tp, tv = p0, v0; mp, mv = p0, v0; seen_new = False
            for i, a in enumerate(acts, 1):
                q = (tp, tv, a)
                if q not in taught: seen_new = True
                tp, tv = step(tp, tv, a)
                with torch.no_grad():
                    o = read_out(net(encode([(mp, mv, a)], CODE)), OUT)[0]
                mp, mv = int(o[0]), int(o[1])
                mp = max(-5, min(P + 4, mp)); mv = max(-VM, min(VM, mv))      # a wild answer is clipped so it can be fed back
                if i in KS:
                    res[i].append(int((mp, mv) == (tp, tv))); touched[i].append(int(seen_new))
    return res, touched


def run_one(seed):
    out = {}
    for arm, frac in (("taught67", 2 / 3), ("taught83", 5 / 6), ("taught100", 1.0)):
        held = split_states(seed, frac) if frac < 1 else set()
        tr, he = split_questions(QUESTIONS, held)
        net, r = grow_fit(encode(tr, CODE), targets(tr), seed, out=OUT)
        res, touched = rollouts(net, set(tr), seed)
        m = dict(fit=int(r["fit"]), hidden=r["hidden"], one_step_held=accuracy(net, encode(he, CODE), targets(he)) if he else None)
        for k in KS:
            m[f"exact_k{k}"] = float(np.mean(res[k]))
            t = np.array(touched[k]); a = np.array(res[k])
            m[f"share_untaught_path_k{k}"] = float(t.mean())
            m[f"exact_k{k}_taught_path"] = float(a[t == 0].mean()) if (t == 0).any() else None
            m[f"exact_k{k}_untaught_path"] = float(a[t == 1].mean()) if (t == 1).any() else None
        out[arm] = m
    return out


def table(results):
    A = results["arms"]
    for arm in A:
        print(arm, {m: (round(med(v), 3) if all(x is not None for x in v) else None) for m, v in A[arm].items()})


EXP = dict(
    id="w004-several-steps-ahead", representation="thermo inputs, number2 answers (one number each, position in units of 3)",
    question="If the one-step predictor is fed its own answer to look several steps ahead, how fast does the exact share fall with the number of steps, with part of the states held back, and does a path that stays on taught questions stay exact?",
    hypothesis="A path over taught questions is exact at every depth, because the network fits every taught question. A path that touches one untaught question is right only as often as the one-step held-back accuracy, and after a wrong answer the path is lost, so the exact share over all paths falls with depth roughly as the one-step accuracy to the power of the number of untaught questions touched.",
    prediction={"all": [
        {"measure": "exact_k8", "arm": "taught100", "is": ">=", "value": 1.0},
        {"measure": "exact_k8_taught_path", "arm": "taught67", "is": ">=", "value": 1.0},
        {"measure": "exact_k1", "arm": "taught67", "is": ">", "value": 0.7},
        {"measure": "exact_k8", "arm": "taught67", "is": "<", "value": 0.5},
        {"measure": "exact_k8", "arm": "taught83", "is": ">", "than_arm": "taught67", "times": 1.0},
    ]},
    arms={"taught67": "two thirds of the states taught", "taught83": "five sixths taught", "taught100": "all taught"},
    tasks=["r3 rolled out 1 to 8 steps"],
    budget={"max_steps": 20000, "max_hidden": 40, "weight_decay": 0.003, "rollouts": "112 starts x 3 random push sequences of 8 steps"},
    source="Model-based learning in general (learned dynamics used by looking ahead, e.g. Sutton's Dyna 1991 from memory, not re-read).",
    notes="A rollout step uses the network's own previous answer; a wild answer is clipped to a range the input code can take.")

if __name__ == "__main__":
    main(EXP, run_one, table)
