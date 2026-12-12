"""l019 (l018 rerun after fixing the interpreter: l018 refuted on slipped_first at 0.575 because two practice rules both fired in one step; the language now has an end_step action, an else): the eight named schedules, written as strategies and run by the interpreter (gnlang 0.4), agree with the separate
schedule harness of round two (sched_harness.run_trial, free looks) on tasks mastered, hidden nodes and connections.
Agreement is judged per run: all three equal. 40 fresh sequences of 6 tasks (three-input functions, sched_tasks.py), network
seed per sequence, signed representation, one output per task. The interpreter pays for every look (passes, work); the
harness does not; only the final networks are compared.
    taskset -c 13 .venv/bin/python growing_networks/work/language/l019_schedules_inside_interpreter_with_else.py register|run|report [record]
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.work.language import sched_harness as H, sched_tasks as T, check_sched_inside as C
from growing_networks.work.language import gnlang
from swarm import protocol

HERE = Path(__file__).parent
EXPERIMENT_ID = "l019-schedules-inside-the-interpreter-with-else"
OUT = HERE / "l019_runs.jsonl"
N, K, BASE = 40, 6, 1_900_000
NAMES = list(H.SCHEDULES)
PRED = {"all": [{"measure": "agree", "arm": n, "is": ">=", "value": 0.95, "stat": "mean"} for n in NAMES]}


def sequences():
    rng = np.random.default_rng(BASE)
    return [(T.order_random(rng, *T.draw_set(rng, K)), BASE + q) for q in range(N)]


def run_all():
    done = {(r["arm"], r["q"]) for r in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
    f = open(OUT, "a")
    for q, (seq, seed) in enumerate(sequences()):
        for name in NAMES:
            if (name, q) in done:
                continue
            res, ref = C.run_pair(name, seq, seed)
            m = sum(v == 1.0 for v in res["final_scores"].values())
            agree = int(m == ref["mastered"] and res["hidden"] == ref["hidden"] and res["connections"] == ref["conns"])
            f.write(json.dumps(dict(arm=name, q=q, seed=seed, agree=agree, mastered_inside=m, mastered_harness=ref["mastered"],
                                    hidden_inside=res["hidden"], hidden_harness=ref["hidden"], work_inside=res["work"],
                                    passes_inside=res["passes"], connections=res["connections"])) + "\n"); f.flush()


def results():
    rows = [json.loads(l) for l in OUT.read_text().splitlines()]
    return {"arms": {n: {"agree": [r["agree"] for r in rows if r["arm"] == n], "work": [r["work_inside"] for r in rows if r["arm"] == n]} for n in NAMES}}


def register():
    protocol.register(dict(
        id=EXPERIMENT_ID, agent="language",
        question="Do the schedules, written as strategies and run by the interpreter, agree with round two's separate schedule harness?",
        hypothesis="For each of the eight named schedules, the interpreter run and the harness run end with the same number of tasks "
                   "mastered, the same hidden nodes and the same connections on at least 95% of 40 fresh sequences of six tasks.",
        prediction=PRED, arms={n: f"schedule {n}: strategies/sched-{n}.json against sched_harness.SCHEDULES['{n}']" for n in NAMES},
        tasks=["three-input functions, sched_tasks.py"], representation="signed@0.1; one output per task", seeds=list(range(N)),
        budget={"steps": 3000}, command="taskset -c 13 .venv/bin/python growing_networks/work/language/l019_schedules_inside_interpreter_with_else.py run",
        script="growing_networks/work/language/l019_schedules_inside_interpreter_with_else.py",
        components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
        follows=["l007-simple-schedules"],
        notes="l018 (other seeds) refuted: slipped_first agreed 0.575 because the practice rule for slipped tasks changed the network and the next rule then saw the new network and also practised the newest task; fixed by an end_step action. Fresh sequences. Looks are paid in the interpreter; the comparison is of end states only."))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "register":
        register()
    elif c == "run":
        run_all()
    elif c == "report":
        res = results()
        for n in NAMES:
            a = res["arms"][n]
            print(f"{n:<18} agree {np.mean(a['agree']):.3f} (n={len(a['agree'])}) work {np.mean(a['work']):.0f}")
        print(protocol.judge(PRED, res)["verdict"])
        if len(sys.argv) > 2:
            protocol.report(EXPERIMENT_ID, res, notes="Raw: l019_runs.jsonl")
