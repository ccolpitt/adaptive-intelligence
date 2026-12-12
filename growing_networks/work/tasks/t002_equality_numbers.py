"""t002: "are these two whole numbers (0 to 7) equal?" shown four ways.

Arms: magnitude (one node carrying the size of the number, scaled to -1..1),
one_hot (one node per possible number), binary (the number's three binary
digits as +1/-1), thermometer (node k is +1 when the number is at least k),
and a control, magnitude_shuffled: the same single node, but the sizes are
given to the numbers in a random order per seed, so the order carries no
meaning.

Regime A, all 64 questions are taught: how many steps, and how many hidden
nodes are needed (hidden counts 2, 4, 8, 16).
Regime B, only questions about 0..5 are taught (36 questions); once those are
all right, the 28 questions involving 6 or 7 are asked. The two held-back
questions that are TRUE ((6,6) and (7,7)) are the ones that show whether the
network learned equality or learned the cases; always answering 'no' gets 26
of the 28 held-back questions right and 0 of the 2 true ones.

Output node: identity (linear), read by sign; the tanh output used in t001
got stuck at 63 of 64 on pilot runs because the few true answers saturate it
(see notes). Step size 0.1, start scale 0.5, mastery checked every 10 steps.
Pilot seeds 100-101 only.

Run: python growing_networks/work/tasks/t002_equality_numbers.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from numtasks import *  # noqa: E402,F401,F403
from swarm import protocol  # noqa: E402

EXPERIMENT_ID = "t002-equality-of-numbers"
SEEDS = list(range(10))
ARMS = ["magnitude", "one_hot", "binary", "thermometer", "magnitude_shuffled"]
HIDDEN_A = [2, 4, 8, 16]
HIDDEN_B = [8, 16]
RATE = 0.1
INIT = 0.5
MAX_STEPS = 4000
CHECK = 10


def rep_for(arm, seed):
    if arm == "magnitude_shuffled":
        perm = np.random.default_rng(1000 + seed).permutation(N)
        return NumberRep("magnitude_shuffled", MAGNITUDE.table[perm])
    return REPS[arm]


def net_for(rep, h, seed):
    return make_net(n_in(rep), h, np.random.default_rng(seed), INIT, "identity")


def main():
    prediction = {"all": [
        # one node per number cannot say anything about numbers it was never shown
        {"measure": "heldout_true_right:h8", "arm": "one_hot", "is": "<=", "value": 0},
        # a number line carries the idea, if order is what matters
        {"measure": "heldout_true_right:h8", "arm": "magnitude", "is": ">=", "value": 1},
        # the shuffled control must do worse than the ordered one (lower median)
        {"measure": "heldout_true_right:h8", "arm": "magnitude_shuffled", "is": "<",
         "than_arm": "magnitude", "times": 1.0},
        # binary digits share structure between numbers
        {"measure": "heldout_true_right:h8", "arm": "binary", "is": ">=", "value": 1},
        # harness check: every arm can master all 64 questions with 16 hidden nodes
        *[{"measure": "mastered:h16", "arm": a, "is": ">=", "value": 0.9, "stat": "mean"} for a in ARMS],
    ]}
    dry = "--dry" in sys.argv
    if not dry:
        protocol.register(dict(
            id=EXPERIMENT_ID, agent="tasks",
            question="Of four ways to show a whole number to a network, which one lets a network that "
                     "was taught equality on 0..5 answer the questions about 6 and 7 correctly?",
            hypothesis="Equality of two numbers is the same rule for every number. A showing that puts "
                       "numbers on one line (magnitude) or shares parts between numbers (binary digits) "
                       "lets one learned rule cover unseen numbers; one node per number gives unseen "
                       "numbers untouched nodes, so nothing carries over.",
            prediction=prediction,
            arms={"magnitude": "one node, value v/3.5-1", "one_hot": "8 nodes per number, one on",
                  "binary": "3 nodes per number, binary digits as +1/-1",
                  "thermometer": "7 nodes per number, node k +1 if number >= k else -1",
                  "magnitude_shuffled": "control: magnitude node, order of sizes scrambled per seed"},
            tasks=[EQUAL.key, EQUAL_TRAIN.key, EQUAL_HELD.key], representation="see arms",
            seeds=SEEDS,
            budget={"max_steps": MAX_STEPS, "rate": RATE, "init": INIT, "hidden_A": HIDDEN_A,
                    "hidden_B": HIDDEN_B, "mastery_checked_every_steps": CHECK},
            command=".venv/bin/python growing_networks/work/tasks/t002_equality_numbers.py",
            script="growing_networks/work/tasks/t002_equality_numbers.py",
            components=protocol.component_versions(
                ["network", "task ladder", "representation", "evaluator",
                 "experiment protocol", "verdict calculator"]),
        ))
    results = {"arms": {a: {} for a in ARMS}}
    t0 = time.time()
    for arm in ARMS:
        per = results["arms"][arm]
        mastered_by_h = {}
        for h in HIDDEN_A:
            steps = []
            for s in SEEDS:
                rep = rep_for(arm, s)
                steps.append(train(net_for(rep, h, s), EQUAL, rep, RATE, MAX_STEPS, check_every=CHECK))
            per[f"steps:h{h}"] = steps
            per[f"mastered:h{h}"] = [int(v is not None) for v in steps]
            mastered_by_h[h] = [v is not None for v in steps]
        per["min_hidden"] = [next((h for h in HIDDEN_A if mastered_by_h[h][i]), None) for i in range(len(SEEDS))]
        for h in HIDDEN_B:
            st, right, true_right, false_right, learned = [], [], [], [], []
            for s in SEEDS:
                rep = rep_for(arm, s)
                net = net_for(rep, h, s)
                v = train(net, EQUAL_TRAIN, rep, RATE, MAX_STEPS, check_every=CHECK)
                st.append(v)
                if v is None:
                    right.append(None); true_right.append(None); false_right.append(None)
                    continue
                right.append(evaluator.score(net, EQUAL_HELD, rep)["correct"])
                true_right.append(evaluator.score(net, EQUAL_HELD_TRUE, rep)["correct"])
                false_right.append(evaluator.score(net, EQUAL_HELD_FALSE, rep)["correct"])
            per[f"steps_train:h{h}"] = st
            per[f"heldout_right:h{h}"] = right          # out of 28
            per[f"heldout_true_right:h{h}"] = true_right  # out of 2
            per[f"heldout_false_right:h{h}"] = false_right  # out of 26
        print(arm, "done", round(time.time() - t0), "s", flush=True)

    judged = protocol.judge(prediction, results)
    print("verdict:", judged["verdict"])
    for p in judged["parts"]:
        print(p)
    lines = ["arm                 min_hidden per seed | mastered h2,4,8,16 | median steps (h8,h16) | B(h8): trained / held-out 28 right / true 2 right"]
    for arm in ARMS:
        r = results["arms"][arm]
        m = [sum(r[f"mastered:h{h}"]) for h in HIDDEN_A]
        med = []
        for h in (8, 16):
            v = sorted(float("inf") if x is None else x for x in r[f"steps:h{h}"])
            med.append("never" if (v[4] + v[5]) / 2 == float("inf") else int((v[4] + v[5]) / 2))
        lines.append(f"{arm:<20}{r['min_hidden']} {m} {med}")
        for h in HIDDEN_B:
            lines.append(f"   B h{h}: trained {sum(x is not None for x in r[f'steps_train:h{h}'])}/10  "
                         f"held-out right {r[f'heldout_right:h{h}']}  true right {r[f'heldout_true_right:h{h}']}")
    table = "\n".join(lines)
    print(table)
    (HERE / "t002_table.txt").write_text(table + "\n")
    if not dry:
        protocol.report(EXPERIMENT_ID, results, notes="table: growing_networks/work/tasks/t002_table.txt")


if __name__ == "__main__":
    main()
