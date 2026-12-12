"""t003: what codes do numbers settle on when each number gets d=5 free
numbers, trained by the same error signal as the connections?

Tasks: equal (a == b), plus_one (b == a + 1), less (a < b), each over 0..7
(64 questions). Control arm `start`: the codes before any training (same
seeds), measured the same way; with 8 numbers and 5 directions a random set of
codes already looks partly ordered, so the control is what gives the numbers
meaning.

Measures per run (see learned_codes.code_measures): order (largest |Spearman|
between the number and any principal direction of the 8 codes), order_pc1,
distance (Spearman between |a-b| and code distance over all pairs), shift
(mean cosine between consecutive steps code(a+1)-code(a); 1 = adding one is
the same move every time), spread.

Run: python growing_networks/work/tasks/t003_learned_codes.py
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
from learned_codes import *  # noqa
from swarm import protocol

EXPERIMENT_ID = "t003-learned-number-codes"
SEEDS = list(range(10))
D, H, RATE, MAXS, SCALE = 5, 16, 0.1, 6000, 0.2
LESS = number_task("less0-7", lambda a, b: a < b)
TASKS = {"equal": EQUAL, "plus_one": SUCC, "less": LESS}
MEAS = ("order", "order_pc1", "distance", "shift", "spread")


def main():
    prediction = {"all": [
        *[{"measure": "mastered", "arm": a, "is": ">=", "value": 0.9, "stat": "mean"} for a in TASKS],
        # comparison needs a direction: its codes should line up with the number far more than at the start
        {"measure": "order_pc1", "arm": "less", "is": ">", "than_arm": "start", "times": 1.5},
        # adding one needs the same move each time: more regular steps than at the start
        {"measure": "shift", "arm": "plus_one", "is": ">", "than_arm": "start", "times": 1.0},
        {"measure": "distance", "arm": "plus_one", "is": ">", "than_arm": "start", "times": 1.0},
        # equality only needs 8 distinct codes; no reason for an order
        {"measure": "order_pc1", "arm": "equal", "is": "<=", "than_arm": "start", "times": 1.3},
    ]}
    dry = "--dry" in sys.argv
    if not dry:
        protocol.register(dict(
            id=EXPERIMENT_ID, agent="tasks",
            question="When every number starts with arbitrary small free codes, which codes does a network "
                     "settle on for equality, for 'is b = a + 1', and for 'is a < b'? Are they in order?",
            hypothesis="Only tasks that depend on order (a < b, a + 1) pull the codes into a line with "
                       "regular steps; equality settles on distinct but unordered codes.",
            prediction=prediction,
            arms={"start": "control: the random codes before training (same seeds, measured the same way)",
                  "equal": "trained on a == b", "plus_one": "trained on b == a + 1",
                  "less": "trained on a < b"},
            tasks=[t.key for t in TASKS.values()], representation="learned codes, 5 numbers per value, shared by both positions",
            seeds=SEEDS,
            budget={"max_steps": MAXS, "rate": RATE, "code_dims": D, "hidden": H, "code_init_scale": SCALE},
            command=".venv/bin/python growing_networks/work/tasks/t003_learned_codes.py",
            script="growing_networks/work/tasks/t003_learned_codes.py",
            components=protocol.component_versions(
                ["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            source="Nanda et al 2023 (abstract checked) for studying learned number codes",
        ))
    res = {"arms": {a: {m: [] for m in MEAS} | {"mastered": [], "steps": []} for a in ["start", *TASKS]}}
    saved = {}
    for name, task in TASKS.items():
        for s in SEEDS:
            r = train_codes(task, D, H, s, RATE, MAXS, code_scale=SCALE)
            res["arms"][name]["steps"].append(r["steps"])
            res["arms"][name]["mastered"].append(int(r["steps"] is not None))
            cm = code_measures(r["codes"])
            for m in MEAS:
                res["arms"][name][m].append(cm[m])
            if name == "equal":     # codes before training do not depend on the task
                cm0 = code_measures(r["init_codes"])
                for m in MEAS:
                    res["arms"]["start"][m].append(cm0[m])
                res["arms"]["start"]["mastered"].append(0); res["arms"]["start"]["steps"].append(None)
            saved[f"{name}:{s}"] = {"codes": np.round(r["codes"], 3).tolist(), "steps": r["steps"]}
        print(name, "done", flush=True)
    judged = protocol.judge(prediction, res)
    print("verdict:", judged["verdict"])
    for p in judged["parts"]: print(p)
    import json
    (HERE / "t003_codes.json").write_text(json.dumps(saved))
    lines = []
    for a, r in res["arms"].items():
        lines.append(f"{a:<9} mastered {sum(r['mastered'])}/10 median steps "
                     f"{np.median([np.inf if x is None else x for x in r['steps']])}  " +
                     "  ".join(f"{m} {np.median(r[m]):.2f}" for m in MEAS))
    print("\n".join(lines))
    (HERE / "t003_table.txt").write_text("\n".join(lines) + "\n")
    if not dry:
        protocol.report(EXPERIMENT_ID, res, notes="codes: growing_networks/work/tasks/t003_codes.json; table t003_table.txt")


if __name__ == "__main__":
    main()
