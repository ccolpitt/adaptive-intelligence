"""t014: ONE network up the whole ladder (16 rungs), under three ways of showing numbers.

Rule used (all from rounds one and two, written in r3_climb.py):
  * grow when stalled: error not down 3% in 200 steps and rung not mastered -> add nodes (1, then half of the
    nodes this rung has added so far, at most 64 at a time), each the best of 24 random candidates by
    correlation with the current error ("lined up");
  * freeze what old rungs depend on, new rung reads it: here ALL earlier hidden nodes and answer nodes are frozen
    (a stronger form than the 'only what is depended on' rule; a cheaper pass-one test comes later) and the new
    rung's answer nodes read every existing hidden node;
  * go back to a rung that slips: not needed when everything is frozen (every earlier rung is checked at the end
    of each rung for free as a verification, and those tests are NOT counted in work because nothing changed them);
  * Adam, i.e. a step size per connection (rate 0.01 for rungs with under 100 questions, 0.004 above).
Arms: climb_<rep> = one network taught 16 rungs in order; scratch_<rep> = each rung taught to a fresh network
with the same rule. Representation of numbers: onehot (8 nodes per number slot), magnitude (1 node), binary (3).
Seeds 10, 11, 12 (pilot seeds 100, 101 were used to set the rates and the 3% / 200-step stall rule).
Measures per seed: rungs_kept = highest rung index such that it and every rung below it is mastered and still
right at the end of the climb; hidden_total; conn_total; work_total (connection uses, training passes counted);
per rung: mastered, work, steps, new_nodes (climb) or hidden (scratch).
Command: taskset -c 14 .venv/bin/python growing_networks/work/tasks/t014_one_network_ladder.py
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
import numpy as np  # noqa: E402
from r3_climb import RUNGS, REPS, climb  # noqa: E402
from swarm import protocol  # noqa: E402

EXPERIMENT_ID = "t014-one-network-ladder"
SEEDS = [10, 11, 12]
PARTIAL = HERE / "t014_partial.json"


def run_all():
    done = json.loads(PARTIAL.read_text()) if PARTIAL.exists() else {}
    for seed in SEEDS:
        for rep in REPS:
            key = f"climb|{rep}|{seed}"
            if key not in done:
                t = time.time()
                net, rows = climb(rep, seed, mode="freeze")
                done[key] = dict(rows=rows, secs=time.time() - t)
                PARTIAL.write_text(json.dumps(done)); print(key, round(time.time() - t), "s", flush=True)
            for r in RUNGS:
                key = f"scratch|{rep}|{seed}|{r}"
                if key not in done:
                    t = time.time()
                    _, rows = climb(rep, seed, rungs=[r], mode="freeze")
                    done[key] = dict(rows=rows, secs=time.time() - t)
                    PARTIAL.write_text(json.dumps(done))
            print("scratch", rep, seed, "done", flush=True)
    return done


def collect(done):
    res = {"arms": {}}
    for rep in REPS:
        c, s = {}, {}
        for seed in SEEDS:
            rows = done[f"climb|{rep}|{seed}"]["rows"]
            k = 0
            for row in rows:
                if row["mastered"] and row["all_kept"]:
                    k += 1
                else:
                    break
            c.setdefault("rungs_kept", []).append(k)
            c.setdefault("hidden_total", []).append(rows[-1]["hidden"])
            c.setdefault("conn_total", []).append(rows[-1]["conn"])
            c.setdefault("work_total", []).append(sum(r["work"] for r in rows))
            sr = {r: done[f"scratch|{rep}|{seed}|{r}"]["rows"][0] for r in RUNGS}
            s.setdefault("hidden_total", []).append(sum(v["hidden"] for v in sr.values()))
            s.setdefault("conn_total", []).append(sum(v["conn"] for v in sr.values()))
            s.setdefault("work_total", []).append(sum(v["work"] for v in sr.values()))
            s.setdefault("rungs_kept", []).append(sum(1 for v in sr.values() if v["mastered"]))
            for row in rows:
                c.setdefault(f"work:{row['rung']}", []).append(row["work"])
                c.setdefault(f"new_nodes:{row['rung']}", []).append(row["new_nodes"])
                c.setdefault(f"steps:{row['rung']}", []).append(row["steps"])
            for r, v in sr.items():
                s.setdefault(f"work:{r}", []).append(v["work"])
                s.setdefault(f"new_nodes:{r}", []).append(v["hidden"])
                s.setdefault(f"steps:{r}", []).append(v["steps"])
        res["arms"][f"climb_{rep}"] = c
        res["arms"][f"scratch_{rep}"] = s
    return res


def main():
    prediction = {"all": [
        {"measure": "rungs_kept", "arm": f"climb_{rep}", "is": ">=", "value": len(RUNGS), "stat": "min"} for rep in REPS
    ] + [
        # sharing: one network is smaller than the separate networks, in every representation
        {"measure": "hidden_total", "arm": f"climb_{rep}", "is": "<", "than_arm": f"scratch_{rep}", "times": 1.0,
         "stat": "median"} for rep in REPS
    ] + [
        # carry-over: the first rung that reads what the one before already holds costs at least 5 times less work
        {"measure": "work:B1", "arm": f"climb_{rep}", "is": "<", "than_arm": f"scratch_{rep}", "times": 0.2} for rep in REPS
    ] + [
        # the number shown by one node is the smallest network? No: predicted the largest, because a bracket is read
        # off values that are one node apart in size
        {"measure": "hidden_total", "arm": "climb_magnitude", "is": ">", "than_arm": "climb_onehot", "times": 1.0},
    ]}
    protocol.register(dict(
        id=EXPERIMENT_ID, agent="tasks",
        question="Can ONE network climb all 16 rungs (copy ... brackets B4) with every earlier rung kept, how much "
                 "smaller and cheaper is that than 16 separate networks, and does the way numbers are shown change it?",
        hypothesis="Grow when stalled with lined-up nodes, freeze everything earlier, new rung reads old nodes, Adam: "
                   "every rung mastered and kept in all three representations; the one network is smaller than the sum "
                   "of separate networks; B1 (same questions as calc, smaller numbers) is far cheaper in the climb; "
                   "the magnitude node needs the most nodes (predicted from the pilot on seed 100: 494 against 250 and 241).",
        prediction=prediction,
        arms={f"climb_{r}": f"one network, 16 rungs in order, numbers shown as {r}" for r in REPS} |
             {f"scratch_{r}": f"16 fresh networks, each one rung, numbers as {r}" for r in REPS},
        tasks=RUNGS, representation="onehot | magnitude | binary", seeds=SEEDS,
        budget={"rate_small": 0.01, "rate_big": 0.004, "max_steps_small": 6000, "max_steps_big": 40000,
                "core": 14},
        command="taskset -c 14 .venv/bin/python growing_networks/work/tasks/t014_one_network_ladder.py",
        script="growing_networks/work/tasks/t014_one_network_ladder.py",
        components=protocol.component_versions(["network", "task ladder", "representation", "evaluator",
                                                 "experiment protocol", "verdict calculator"]),
        source="rounds one and two of this stream (grow when stalled, freeze-and-read, Adam for brackets)"))
    done = run_all()
    res = collect(done)
    judged = protocol.judge(prediction, res)
    print("verdict", judged["verdict"])
    protocol.report(EXPERIMENT_ID, res, notes="work counts every training pass x all connections; stability tests of "
                    "frozen rungs are verification only and not counted (nothing can change them).")
    json.dump(res, open(HERE / "t014_results.json", "w"))
    protocol.post("tasks", "finding", f"{EXPERIMENT_ID}: verdict {judged['verdict']}. Table in "
                  "growing_networks/work/tasks/t014_table.txt", stream="growing networks", refs=[EXPERIMENT_ID])


if __name__ == "__main__":
    main()
