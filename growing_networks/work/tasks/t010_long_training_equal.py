"""t010: does 'equal' (and 'one more') ever carry to numbers that were never taught, if training
runs far past mastery, with and without a pull of every strength toward zero (weight decay)?

Tasks on numbers 0..7: equal (a = b) and one_more (b = a + 1); one yes/no answer node (identity,
right when its sign is right); inputs: the two numbers each shown by one of three number codes
  magnitude    one node, size scaled to -1..1
  binary       three nodes, +1/-1 digits
  thermometer  seven nodes, node k is +1 when the number is at least k
(one node per number carries nothing to a number never shown, by construction, and is left out.)
Splits: 'interior'  taught on 0,1,2,5,6,7 (all pairs of those), held back: every question with a 3 or a 4
        'extrap'    taught on 0..5, held back: every question with a 6 or a 7
One hidden layer of 32, Adam step 0.003, 60,000 steps (mastery of the taught questions comes in
roughly 100 to 3,000), strengths start normal(0, 0.5). wd is the pull: after each step every connection
strength is multiplied by (1 - step*wd): wd 0 (none) or 3.0 (0.9% per 100 steps).
Measures per seed: steps to first mastery of the taught questions; held-back share right and held-back TRUE
questions right, at first mastery and at the end; the best held-back share seen at any time (checked every 1,000 steps)
and whether it reached 1.0 after the taught questions had been mastered for 10,000 steps ('late jump').
Seeds 30..34 (pilot seeds 100, 101, see notes.md).
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from numtasks import MAGNITUDE, BINARY, THERMOMETER  # noqa: E402
import fastnet  # noqa: E402
from swarm import protocol  # noqa: E402

EXPERIMENT_ID = "t010-long-training-equal"
SEEDS = list(range(30, 35))
REPS = {"magnitude": MAGNITUDE, "binary": BINARY, "thermometer": THERMOMETER}
TASKS = {"equal": lambda a, b: a == b, "one_more": lambda a, b: b == a + 1}
SPLITS = {"interior": {3, 4}, "extrap": {6, 7}}
WD = {"wd0": 0.0, "wd3": 3.0}
STEPS, RATE, CHECK = 60000, 0.003, 1000


def cell_data(task, split, rep):
    hold = SPLITS[split]
    rows = [(a, b) for a in range(8) for b in range(8)]
    x = np.array([np.concatenate([rep.table[a], rep.table[b]]) for a, b in rows])
    y = np.array([[1.0 if TASKS[task](a, b) else -1.0] for a, b in rows])
    held = np.array([(a in hold) or (b in hold) for a, b in rows])
    return x, y, held


def one(task, split, rep_name, wd, seed):
    x, y, held = cell_data(task, split, REPS[rep_name])
    xt, yt, xh, yh = x[~held], y[~held], x[held], y[held]
    true_h = (yh[:, 0] > 0)
    net = fastnet.Net(x.shape[1], [32], 1, np.random.default_rng(seed), 0.5)
    first = None
    curve = []
    for blk in range(STEPS // CHECK):
        st, _ = fastnet.train(net, xt, yt, RATE, CHECK, opt="adam", wd=WD[wd], check_every=CHECK)
        # note: Adam state restarts each block (a 1,000-step block); fine for a long run
        okh = net.ok(xh, yh)
        mast = bool(net.ok(xt, yt).all())
        if mast and first is None:
            first = (blk + 1) * CHECK
            at_first = (float(okh.mean()), float(okh[true_h].mean()) if true_h.any() else None)
        curve.append((float(okh.mean()), float(okh[true_h].mean()) if true_h.any() else None, mast))
    final = curve[-1]
    late = [c for i, c in enumerate(curve) if first and (i + 1) * CHECK >= first + 10000]
    jump = int(any(c[0] >= 1.0 for c in late)) if late else 0
    return dict(first=first, at_first=at_first if first else None, final_all=final[0], final_true=final[1],
                best_all=max(c[0] for c in curve), jump=jump, mastered_end=int(final[2]))


def main():
    cells = [(t, s, r, w) for t in TASKS for s in SPLITS for r in REPS for w in WD]
    name = lambda c: "|".join(c)
    prediction = {"all": [
        # extrapolation: no code carries equality to 6 and 7, even with the pull and 60,000 steps
        *[{"measure": "final_true", "arm": name(("equal", "extrap", r, "wd3")), "is": "<=", "value": 0.5, "stat": "mean"}
          for r in REPS],
        # no late jump anywhere on extrapolation
        *[{"measure": "jump", "arm": name(("equal", "extrap", r, w)), "is": "<=", "value": 0.2, "stat": "mean"}
          for r in REPS for w in WD],
        # interior: magnitude carries with the pull at least as well as without
        {"measure": "final_all", "arm": name(("equal", "interior", "magnitude", "wd3")), "is": ">=",
         "than_arm": name(("equal", "interior", "magnitude", "wd0")), "times": 1.0},
        # harness check: the taught questions get mastered in every cell with no pull
        *[{"measure": "mastered_end", "arm": name(("equal", "interior", r, "wd0")), "is": ">=", "value": 0.8, "stat": "mean"}
          for r in REPS],
    ]}
    dry = "--dry" in sys.argv
    if not dry:
        protocol.register(dict(
            id=EXPERIMENT_ID, agent="tasks",
            question="Does 'equal' carry to numbers never taught if training goes far past mastery, with or without a pull toward small strengths?",
            hypothesis="No jump appears for numbers outside the taught range (6 and 7); inside the taught range "
                       "(3 and 4 with 0,1,2,5,6,7 taught) the single-size-node code carries, and the pull does not hurt.",
            prediction=prediction, arms={name(c): "task|split|code|pull" for c in cells},
            tasks=list(TASKS), representation=",".join(REPS), seeds=SEEDS,
            budget={"steps": STEPS, "rate": RATE, "hidden": 32, "wd": WD},
            command=".venv/bin/python growing_networks/work/tasks/t010_long_training_equal.py",
            script="growing_networks/work/tasks/t010_long_training_equal.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
        ))
    res = {"arms": {}}
    t0 = time.time()
    lines = []
    for c in cells:
        out = [one(*c, s) for s in SEEDS]
        arm = {k: [o[k] for o in out] for k in ("first", "final_all", "final_true", "best_all", "jump", "mastered_end")}
        arm["at_first_all"] = [o["at_first"][0] if o["at_first"] else None for o in out]
        res["arms"][name(c)] = arm
        f = lambda v: np.round(np.nanmean([x for x in v if x is not None]), 3) if any(x is not None for x in v) else None
        lines.append(f"{name(c):<38} mastered {sum(arm['mastered_end'])}/5 first {arm['first']}  held-back all at first {f(arm['at_first_all'])} "
                     f"final {f(arm['final_all'])} true final {f(arm['final_true'])} best {f(arm['best_all'])} jumps {sum(arm['jump'])}/5")
        print(lines[-1], f"{time.time()-t0:.0f}s", flush=True)
        (HERE / "t010_partial.json").write_text(json.dumps(res))
    judged = protocol.judge(prediction, res)
    print("verdict:", judged["verdict"])
    (HERE / "t010_table.txt").write_text("\n".join(lines) + "\n")
    if not dry:
        protocol.report(EXPERIMENT_ID, res, notes="table t010_table.txt")


if __name__ == "__main__":
    main()
