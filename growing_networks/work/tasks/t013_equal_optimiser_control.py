"""t013: control for t010. t010 found that 'equal' and 'one more' carry to the untaught numbers 6 and 7 for the
single-size-node code, where round one (plain descent, stopped at first mastery) found 0 of 10 seeds for 'equal'.
Is the difference the step rule (Adam against plain descent) or the long training?

Task: equal and one_more on 0..7, taught 0..5 (every question with a 6 or a 7 held back), magnitude code,
one hidden layer, identity answer node. Arms (all strengths start normal(0, 0.5)):
  gd_h32    plain descent, step 0.1, 32 hidden      gd_h8   plain descent, step 0.1, 8 hidden (round one's size)
  adam_h32  Adam, step 0.003, 32 hidden (t010's setting, no pull)
Each trained to first mastery of the taught questions, scored on the held-back ones (at_first), then trained on to 20,000
steps in total and scored again (final). Seeds 50..54 (fresh; pilot seeds were 100, 101).
Measures: mastered_first (0/1), at_first, final (share of the 28 held-back questions right), true_final (the two true ones).
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from numtasks import MAGNITUDE  # noqa: E402
import fastnet  # noqa: E402
from swarm import protocol  # noqa: E402

EXPERIMENT_ID = "t013-equal-optimiser-control"
SEEDS = list(range(50, 55))
TASKS = {"equal": lambda a, b: a == b, "one_more": lambda a, b: b == a + 1}
ARMS = {"gd_h32": dict(h=32, opt="gd", rate=0.1), "gd_h8": dict(h=8, opt="gd", rate=0.1),
        "adam_h32": dict(h=32, opt="adam", rate=0.003)}
TOTAL = 20000


def one(task, cfg, seed):
    rows = [(a, b) for a in range(8) for b in range(8)]
    x = np.array([np.concatenate([MAGNITUDE.table[a], MAGNITUDE.table[b]]) for a, b in rows])
    y = np.array([[1.0 if TASKS[task](a, b) else -1.0] for a, b in rows])
    held = np.array([a >= 6 or b >= 6 for a, b in rows])
    xt, yt, xh, yh = x[~held], y[~held], x[held], y[held]
    tr = yh[:, 0] > 0
    net = fastnet.Net(2, [cfg["h"]], 1, np.random.default_rng(seed), 0.5)
    st, _ = fastnet.train(net, xt, yt, cfg["rate"], TOTAL, opt=cfg["opt"], check_every=10)
    at_first = float(net.ok(xh, yh).mean())
    if st is not None and st < TOTAL:
        fastnet.train(net, xt, yt, cfg["rate"], TOTAL - st, opt=cfg["opt"], check_every=TOTAL)
    ok = net.ok(xh, yh)
    return dict(mastered_first=int(st is not None), at_first=at_first, final=float(ok.mean()),
                true_final=float(ok[tr].mean()) if tr.any() else None, first=st)


def main():
    prediction = {"all": [
        # the step rule is what matters: plain descent at first mastery and after 20,000 steps does not carry equality
        {"measure": "final", "arm": "equal|gd_h8", "is": "<=", "value": 0.9, "stat": "mean"},
        {"measure": "final", "arm": "equal|gd_h32", "is": "<", "than_arm": "equal|adam_h32", "times": 1.0, "stat": "mean"},
        {"measure": "final", "arm": "equal|adam_h32", "is": ">=", "value": 0.95, "stat": "mean"},
        {"measure": "final", "arm": "one_more|gd_h32", "is": "<", "than_arm": "one_more|adam_h32", "times": 1.0, "stat": "mean"},
    ]}
    dry = "--dry" in sys.argv
    if not dry:
        protocol.register(dict(
            id=EXPERIMENT_ID, agent="tasks",
            question="Does 'equal' carry to the untaught numbers 6 and 7 because of the step rule (Adam) or because of long training?",
            hypothesis="The step rule: plain descent does not carry, even for 20,000 steps; Adam does.",
            prediction=prediction, arms={f"{t}|{a}": json_ for t in TASKS for a, json_ in ((k, str(v)) for k, v in ARMS.items())},
            tasks=list(TASKS), representation="magnitude", seeds=SEEDS, budget={"total_steps": TOTAL},
            command=".venv/bin/python growing_networks/work/tasks/t013_equal_optimiser_control.py",
            script="growing_networks/work/tasks/t013_equal_optimiser_control.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
        ))
    res = {"arms": {}}
    lines = []
    t0 = time.time()
    for t in TASKS:
        for a, cfg in ARMS.items():
            out = [one(t, cfg, s) for s in SEEDS]
            res["arms"][f"{t}|{a}"] = {k: [o[k] for o in out] for k in out[0]}
            r = res["arms"][f"{t}|{a}"]
            lines.append(f"{t:<9}{a:<9} mastered {sum(r['mastered_first'])}/5 first {r['first']} held-back at first {np.round(r['at_first'], 2).tolist()} final {np.round(r['final'], 2).tolist()}")
            print(lines[-1], f"{time.time()-t0:.0f}s", flush=True)
    judged = protocol.judge(prediction, res)
    print("verdict:", judged["verdict"])
    (HERE / "t013_table.txt").write_text("\n".join(lines) + "\n")
    if not dry:
        protocol.report(EXPERIMENT_ID, res, notes="table t013_table.txt")


if __name__ == "__main__":
    main()
