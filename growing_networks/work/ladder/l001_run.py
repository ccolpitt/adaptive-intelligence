"""l001: what the ladder climb reuses, what it really costs, and what letting hidden nodes read hidden nodes does.

Registered before running (see the prediction in main()). Four arms per (representation, seed):
  flat_climb    one network, 16 tasks in order, hidden nodes read only the inputs (round three's rule, re-run)
  deep_climb    the same, but a new hidden node also reads the 12 earlier hidden nodes with the largest attribution
                for the task at hand (attribution = mean |activation x gradient of the loss with respect to it|)
  flat_scratch  each task taught to a fresh network alone, flat rule
  deep_scratch  each task alone, deep rule
Representations: binary (3 nodes per number, digits +1/-1) and onehot (8 nodes per number, one per value).
Fresh seeds 200-209 (pilot seeds 10 and 11 were used to debug the code and choose the number of sources, 12).
Command: taskset -c 3 .venv/bin/python growing_networks/work/ladder/l001_run.py [run|collect]
Results are written to l001_partial.json after every run so a stop loses at most one run.
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lcore  # noqa: E402
from lcore import RUNGS  # noqa: E402

PARTIAL = HERE / "l001_partial.json"
SEEDS = list(range(200, 210))
REPS = os.environ.get("L001_REPS", "binary,onehot").split(",")
ARMS = {"flat_climb": (False, True), "deep_climb": (True, True), "flat_scratch": (False, False),
        "deep_scratch": (True, False)}


def slim(rows):
    out = []
    for r in rows:
        r = dict(r)
        out.append(r)
    return out


def run_all():
    done = json.loads(PARTIAL.read_text()) if PARTIAL.exists() else {}
    for rep in REPS:
        for seed in SEEDS:
            for arm in ("flat_climb", "flat_scratch", "deep_climb", "deep_scratch"):
                key = f"{arm}|{rep}|{seed}"
                if key in done:
                    continue
                deep, is_climb = ARMS[arm]
                t = time.time()
                if is_climb:
                    _, rows = lcore.climb(rep, seed, deep=deep)
                else:
                    rows = []
                    for r in RUNGS:
                        _, rr = lcore.climb(rep, seed, rungs=[r], deep=deep)
                        rows.append(rr[0])
                done[key] = dict(rows=slim(rows), secs=time.time() - t)
                PARTIAL.write_text(json.dumps(done))
                print(key, round(time.time() - t), "s", flush=True)
    return done


EXPERIMENT_ID = "l001-ladder-reuse-cost-deep"


def prediction(rep="binary"):
    fc, dc, fs, ds = (f"{a}_{rep}" for a in ("flat_climb", "deep_climb", "flat_scratch", "deep_scratch"))
    return {"all": [
        # the climb keeps all 16 tasks (replicates round three)
        {"measure": "tasks_kept", "arm": fc, "is": ">=", "value": 16, "stat": "min"},
        # reuse is real up to B1 (coordinator's check on 3 runs): add and B1 each depend on >= 1 earlier node
        {"measure": "depended_add", "arm": fc, "is": ">=", "value": 1, "stat": "min"},
        {"measure": "depended_B1", "arm": fc, "is": ">=", "value": 1, "stat": "min"},
        # the 5.7x is partly the old way of counting: under definition B the climb/alone ratio is below 0.8 x the old ratio
        {"measure": "ratio", "arm": f"ratio_B_{rep}", "is": "<", "than_arm": f"ratio_old_{rep}", "times": 0.8},
        # ... but it is still more expensive than 16 separate networks
        {"measure": "ratio", "arm": f"ratio_B_{rep}", "is": ">", "value": 1.0},
        # hidden-reads-hidden: bracket tasks (B2+B3+B4) need under half the new nodes
        {"measure": "bracket_new_nodes", "arm": dc, "is": "<", "than_arm": fc, "times": 0.5},
        # ... and B3 takes fewer steps in the deep climb than the deep rule alone
        {"measure": "steps_B3", "arm": dc, "is": "<", "than_arm": ds, "times": 1.0},
        # the climb stays correct with the deep rule
        {"measure": "tasks_kept", "arm": dc, "is": ">=", "value": 16, "stat": "min"},
    ]}


def register():
    from swarm import protocol
    sys.path.insert(0, str(HERE.parents[2]))
    arms = {"flat_climb": "one network, 16 tasks in order, hidden nodes read inputs only (round-three rule)",
            "deep_climb": "as flat_climb but a new hidden node also reads the 12 earlier hidden nodes with the largest attribution",
            "flat_scratch": "16 fresh networks, one task each, flat rule", "deep_scratch": "16 fresh networks, one task each, deep rule"}
    protocol.register(dict(
        id=EXPERIMENT_ID, agent="ladder",
        question="How much of each ladder task runs on nodes built for earlier tasks, how much of the 5.7x climb cost "
                 "is the old way of counting, and does letting hidden nodes read hidden nodes make the bracket tasks cheaper?",
        hypothesis="Reuse is real from 'different' up to B1; the 5.7x is partly counting (other tasks' answer nodes and "
                   "zero inputs were charged) but not wholly (the many frozen nodes are still read forward); letting new "
                   "nodes read old ones halves or better the nodes the bracket tasks add. Refuted if the deep rule adds "
                   "at least half as many bracket nodes as the flat rule.",
        prediction=prediction("binary"),
        arms={f"{a}_binary": d for a, d in arms.items()},
        tasks=RUNGS, representation="binary (primary, 10 seeds); onehot as many seeds as time allows (reported separately)",
        seeds=SEEDS,
        budget={"rate_small": 0.01, "rate_big": 0.004, "max_steps_small": 6000, "max_steps_big": 40000, "core": 3,
                "deep_sources": 12},
        command="taskset -c 3 .venv/bin/python growing_networks/work/ladder/l001_run.py run && "
                "taskset -c 3 .venv/bin/python growing_networks/work/ladder/l001_collect.py",
        script="growing_networks/work/ladder/lcore.py",
        components=protocol.component_versions(["network", "task ladder", "representation", "evaluator",
                                                 "experiment protocol", "verdict calculator"]),
        source="round-three ladder climb t014 (r3_climb.py); definitions of work in wiki/Formal definitions.md section 4"))


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[2]))
    if len(sys.argv) > 1 and sys.argv[1] == "register":
        register()
    else:
        run_all()
