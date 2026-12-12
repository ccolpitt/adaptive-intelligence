"""t012: does teaching the inner expression first make the bracket questions easier?

Wiring from curriculum.py: two small 'inner expression' parts (one reads a, op1, b; one reads b, op2, c; 8 hidden each,
each followed by 7 'value' read-outs) feeding a combining part of 32 hidden nodes that also reads the inputs; 12 answer nodes.
(48 hidden nodes once the linear read-outs are folded away; the folded network is scored by the core evaluator.)
Arms:
  frozen          the inner parts are taught the 27-question 'a op b' task first (Adam, step 0.05), copied into both
                  places and then NOT changed while the rest is taught all 486 bracket questions
  tuned           the same start, but everything is trainable in the second stage
  structure_only  the same wiring, random start, everything trainable, no first stage (separates 'taught first' from 'wired so')
  plain_48        one layer of 48 hidden, no special wiring
Second stage: Adam step 0.01, 20,000 steps. Seeds 10..14 (pilot seeds 100, 101).
Measures: mastered, share of the 486 right at the end, steps (None if never), steps of the first stage.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import curriculum as C  # noqa: E402
import fastnet  # noqa: E402
from swarm import protocol  # noqa: E402

EXPERIMENT_ID = "t012-inner-first"
SEEDS = list(range(10, 15))
H_IN, H_C, STEPS, RATE = 8, 32, 20000, 0.01
ARMS = ["frozen", "tuned", "structure_only", "plain_48"]


def main():
    prediction = {"all": [
        # teaching the inner part first does not raise the share of questions right (same wiring, random start does as well)
        {"measure": "share", "arm": "frozen", "is": "<=", "than_arm": "structure_only", "times": 1.0},
        {"measure": "share", "arm": "tuned", "is": "<=", "than_arm": "structure_only", "times": 1.02},
        # and none of them masters all 486 questions at this size within the budget
        *[{"measure": "mastered", "arm": a, "is": "<=", "value": 0.2, "stat": "mean"} for a in ARMS],
    ]}
    dry = "--dry" in sys.argv
    if not dry:
        protocol.register(dict(
            id=EXPERIMENT_ID, agent="tasks",
            question="If the inner expression (a op b) is taught first and the bracket questions second, are the brackets easier than with the same wiring and no first stage?",
            hypothesis="No. In the pilot (seeds 100, 101, 6,000 steps) the inner-first arms and the same wiring from a random start ended at 0.82 to 0.94 right alike.",
            prediction=prediction, arms={a: a for a in ARMS}, tasks=["e_brackets"], representation="one_hot", seeds=SEEDS,
            budget={"stage2_steps": STEPS, "rate": RATE, "h_in": H_IN, "h_c": H_C},
            command=".venv/bin/python growing_networks/work/tasks/t012_inner_first.py",
            script="growing_networks/work/tasks/t012_inner_first.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
        ))
    task, rep, x, y = C.bracket_data()
    res = {"arms": {a: {"mastered": [], "share": [], "steps": [], "inner_steps": [], "core_checked": []} for a in ARMS}}
    t0 = time.time()
    for s in SEEDS:
        for a in ARMS:
            if a == "plain_48":
                net = fastnet.Net(x.shape[1], [48], 12, np.random.default_rng(s), 0.5)
                st, _ = fastnet.train(net, x, y, RATE, STEPS, opt="adam", check_every=50)
                r = dict(steps=st, share=float(net.ok(x, y).mean()), inner_steps=0, core=net.to_core() if st else None)
            else:
                r = C.run_mode(a, H_IN, H_C, s, rate=RATE, steps=STEPS)
                r["core"] = C.fold_to_core(r.pop("net")) if r["steps"] else None
            A = res["arms"][a]
            A["mastered"].append(int(r["steps"] is not None)); A["share"].append(r["share"]); A["steps"].append(r["steps"])
            A["inner_steps"].append(r["inner_steps"])
            A["core_checked"].append(bool(C.evaluator.score(r["core"], task, rep)["mastered"]) if r["core"] is not None else None)
            print(f"seed {s} {a:<15} mastered {r['steps']} share {r['share']:.3f} inner {r['inner_steps']} {time.time()-t0:.0f}s", flush=True)
        (HERE / "t012_partial.json").write_text(json.dumps(res))
    judged = protocol.judge(prediction, res)
    print("verdict:", judged["verdict"])
    lines = [f"{a:<15} mastered {sum(r['mastered'])}/5 mean share {np.mean(r['share']):.3f} shares {np.round(r['share'], 3).tolist()} steps {r['steps']} inner steps {r['inner_steps']}"
             for a, r in res["arms"].items()]
    (HERE / "t012_table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if not dry:
        protocol.report(EXPERIMENT_ID, res, notes="table t012_table.txt")


if __name__ == "__main__":
    main()
