"""t006 (t004 repeated with other settings and new seeds 20-29: 8 hidden nodes, step size 0.05,
start scale 0.3, budget 8000): does what was learned about equality carry to numbers not yet taught?

Part 1 (inside vs outside the taught range). Teach equality on the numbers
0,1,2,5,6,7 (36 questions) and ask the 28 questions that involve 3 or 4. In
t002 the unseen numbers were 6 and 7, at the end of the range. If a shuffled
code did best there only because the unseen values fell inside the range seen,
then the ordinary magnitude code should now do well too.

Part 2 (cheaper next time). Teach 0..5 to mastery, then teach the full 64
questions: steps needed after 0..5 are known, against steps needed from a
fresh network on all 64 (same seeds, same size). This is the project's
headline measure at the smallest scale.



Run: python growing_networks/work/tasks/t006_carry_over_robustness.py
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from numtasks import *  # noqa
from swarm import protocol

EXPERIMENT_ID = "t006-carry-over-robustness"
SEEDS = list(range(20, 30))
ARMS = ["magnitude", "one_hot", "binary", "thermometer", "magnitude_shuffled"]
H, RATE, INIT, MAXS, CHECK = 8, 0.05, 0.3, 8000, 10
TAUGHT = (0, 1, 2, 5, 6, 7)
MID_TRAIN = number_task("equal_mid_train", lambda a, b: a == b, values=TAUGHT)
MID_HELD = Task("equal_mid_heldout", 2, 1, tuple(c for c in EQUAL.cases if (3 in c[0] or 4 in c[0])))
MID_HELD_TRUE = Task("equal_mid_heldout_true", 2, 1, tuple(c for c in MID_HELD.cases if c[1][0]))


def rep_for(arm, seed):
    if arm == "magnitude_shuffled":
        perm = np.random.default_rng(1000 + seed).permutation(N)
        return NumberRep("magnitude_shuffled", MAGNITUDE.table[perm])
    return REPS[arm]


def net_for(rep, seed):
    return make_net(n_in(rep), H, np.random.default_rng(seed), INIT, "identity")


def main():
    prediction = {"all": [
        # inside the taught range an ordered code interpolates well
        {"measure": "mid_right", "arm": "magnitude", "is": ">=", "value": 24},
        {"measure": "mid_right", "arm": "magnitude", "is": ">", "than_arm": "one_hot", "times": 1.0},
        # having learned 0..5 makes learning 0..7 cheaper than starting from nothing, in every arm
        *[{"measure": "steps_after", "arm": a, "is": "<", "than_arm": a + "_scratch", "times": 0.75} for a in ARMS],
    ]}
    dry = "--dry" in sys.argv
    arms_all = {a: "" for a in ARMS} | {a + "_scratch": "" for a in ARMS}
    already = EXPERIMENT_ID in protocol.experiments()   # registered by a run that was cut off
    if not dry and not already:
        protocol.register(dict(
            id=EXPERIMENT_ID, agent="tasks",
            question="(Robustness of t004 with 8 hidden nodes, step 0.05, start scale 0.3, new seeds.) Does equality learned on some numbers carry to unseen numbers inside the range, "
                     "and does knowing 0..5 make learning 0..7 cheaper?",
            hypothesis="t002 suggested that failure on 6 and 7 is extrapolation, not the code. Then holding "
                       "out 3 and 4 (inside the range) should let ordered magnitude answer most questions. "
                       "Knowing 0..5 should cut the steps needed for all 64 by a quarter or more in every "
                       "arm, because equality of the known numbers is already in place.",
            prediction=prediction,
            arms={**{a: "teach 0..5 to mastery, then all 64 (steps_after); also the middle holdout" for a in ARMS},
                  **{a + "_scratch": "fresh network, all 64 questions (steps_after = steps from nothing)" for a in ARMS}},
            tasks=[EQUAL.key, EQUAL_TRAIN.key, MID_TRAIN.key, MID_HELD.key], representation="see t002 arms",
            seeds=SEEDS,
            budget={"max_steps": MAXS, "rate": RATE, "init": INIT, "hidden": H, "mastery_checked_every": CHECK},
            command=".venv/bin/python growing_networks/work/tasks/t006_carry_over_robustness.py",
            script="growing_networks/work/tasks/t006_carry_over_robustness.py",
            components=protocol.component_versions(
                ["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["t004-carry-over-numbers"],
        ))
    res = {"arms": {a: {} for a in arms_all}}
    for arm in ARMS:
        per, scr = res["arms"][arm], res["arms"][arm + "_scratch"]
        for k in ("mid_right", "mid_true_right", "mid_trained", "steps_first", "steps_after"):
            per[k] = []
        scr["steps_after"] = []
        for s in SEEDS:
            rep = rep_for(arm, s)
            net = net_for(rep, s)
            v = train(net, MID_TRAIN, rep, RATE, MAXS, check_every=CHECK)
            per["mid_trained"].append(int(v is not None))
            if v is None:
                per["mid_right"].append(None); per["mid_true_right"].append(None)
            else:
                per["mid_right"].append(evaluator.score(net, MID_HELD, rep)["correct"])
                per["mid_true_right"].append(evaluator.score(net, MID_HELD_TRUE, rep)["correct"])
            net = net_for(rep, s)
            v1 = train(net, EQUAL_TRAIN, rep, RATE, MAXS, check_every=CHECK)
            per["steps_first"].append(v1)
            v2 = None if v1 is None else train(net, EQUAL, rep, RATE, MAXS, check_every=CHECK)
            per["steps_after"].append(v2)
            scr["steps_after"].append(train(net_for(rep, s), EQUAL, rep, RATE, MAXS, check_every=CHECK))
        print(arm, "done", flush=True)
    judged = protocol.judge(prediction, res)
    print("verdict:", judged["verdict"])
    for p in judged["parts"]: print(p)
    def med(v):
        v = sorted(np.inf if x is None else x for x in v)
        return (v[4] + v[5]) / 2
    lines = []
    for a in ARMS:
        r = res["arms"][a]
        lines.append(f"{a:<19} middle-holdout: trained {sum(r['mid_trained'])}/10, right (of 28) {r['mid_right']}, true right {r['mid_true_right']}")
        lines.append(f"{'':<19} steps for 0..5 (median) {med(r['steps_first'])}; then 0..7: {med(r['steps_after'])}; fresh 0..7: {med(res['arms'][a + '_scratch']['steps_after'])}")
    print("\n".join(lines))
    (HERE / "t006_table.txt").write_text("\n".join(lines) + "\n")
    if not dry:
        protocol.report(EXPERIMENT_ID, res, notes="table t006_table.txt")


if __name__ == "__main__":
    main()
