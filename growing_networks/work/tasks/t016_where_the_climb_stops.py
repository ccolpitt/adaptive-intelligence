"""t016: where does an unprotected climb stop, and what one change passes that rung?

Pilot (seeds 100, 101, onehot, not registered): the plain climb (nothing frozen, go back to a rung only when it slips)
passes copy ... equal and stops at 'less': 'less' is learned but 'equal' falls to 0.95-0.97 (2 to 3 of 64 questions
wrong) and is not restored in 6,000 steps, while the growth rule keeps adding nodes (208). Freezing passes it with 4 hidden nodes.
Arms (rungs copy ... less, 9 rungs): plain | plain_nogrow (no node added while an older rung is being restored) |
plain_slow (step 0.003) | freeze (the change under test: freeze everything earlier, new rung reads it).
Representations: onehot, magnitude, binary. Seeds 20..24. Measures: rungs_kept (highest rung with it and all below mastered and
right at the end), work, hidden, kept_equal.
Command: taskset -c 14 .venv/bin/python growing_networks/work/tasks/t016_where_the_climb_stops.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
from r3_variants import VARIANTS, run  # noqa: E402
from swarm import protocol  # noqa: E402

EID = "t016-where-the-climb-stops"
SEEDS = [20, 21, 22, 23, 24]
REPS = ("onehot", "magnitude", "binary")


def main():
    pred = {"all":
            [{"measure": "rungs_kept", "arm": f"freeze_{r}", "is": ">=", "value": 9, "stat": "min"} for r in REPS] +
            [{"measure": "rungs_kept", "arm": f"plain_{r}", "is": "<=", "value": 8, "stat": "median"} for r in REPS] +
            [{"measure": "rungs_kept", "arm": f"plain_nogrow_{r}", "is": "<=", "value": 8, "stat": "median"} for r in REPS] +
            [{"measure": "work", "arm": f"freeze_{r}", "is": "<", "than_arm": f"plain_{r}", "times": 0.5} for r in REPS]}
    protocol.register(dict(
        id=EID, agent="tasks",
        question="Where does a climb with nothing frozen stop, is it room, the rule, forgetting or the way numbers are shown, and does freezing pass that rung?",
        hypothesis="Without protection the shared nodes drift while 'less' is learned and 'equal' slips by two or three questions; "
                   "the restoring phase cannot repair it (the one-question-wrong wall), growth only inflates the network, so the climb stops at 'less' "
                   "in every representation; slower steps and no growth while restoring do not fix it; freezing does, at about half the work or less.",
        prediction=pred,
        arms={f"{v}_{r}": f"{v}, numbers shown as {r}" for v in VARIANTS for r in REPS},
        tasks=["copy", "not", "and", "or", "same", "different", "expr3", "equal", "less"],
        representation="onehot | magnitude | binary", seeds=SEEDS,
        budget={"max_steps_per_rung": 6000, "rate": 0.01},
        command="taskset -c 14 .venv/bin/python growing_networks/work/tasks/t016_where_the_climb_stops.py",
        script="growing_networks/work/tasks/t016_where_the_climb_stops.py",
        components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
        source="t014 and its pilot on seeds 100, 101"))
    res = {"arms": {}}
    for v in VARIANTS:
        for r in REPS:
            rs = [run(v, r, s) for s in SEEDS]
            res["arms"][f"{v}_{r}"] = {k: [x[k] for x in rs] for k in ("rungs_kept", "hidden", "conn", "work", "kept_equal", "kept_less")}
            res["arms"][f"{v}_{r}"]["first_fail"] = [x["first_fail"] or "none" for x in rs]
            print(v, r, res["arms"][f"{v}_{r}"]["rungs_kept"], res["arms"][f"{v}_{r}"]["first_fail"], flush=True)
    j = protocol.judge(pred, res)
    print("verdict", j["verdict"], [p["verdict"] for p in j["parts"]])
    protocol.report(EID, res, notes="rungs_kept counts rungs from the start; plain arms may fail on 'less' or earlier.")
    json.dump(res, open(HERE / "t016_results.json", "w"))
    protocol.post("tasks", "finding", f"{EID}: verdict {j['verdict']}; table in growing_networks/work/tasks/t016_results.json",
                  stream="growing networks", refs=[EID])


if __name__ == "__main__":
    main()
