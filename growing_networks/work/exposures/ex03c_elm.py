"""ex03b (20261216): rerun of two ex03 arms after fixing a bug in lib.py: the least-squares solver default (gelsy) returned wrong answers when the matrix lost rank; now driver gelsd.

Control = the bank's learner (Adam 0.03, binary cross-entropy, ordered code, default start, smallest hidden size
found by measure.py), in float64, checked after every step. Each other arm changes ONE thing.
Seeds 12010-12014 (5 starts). 30 tasks (tasks30.py). A run is 'not learned' after 3000 showings of each question,
or 20 seconds.

Run: OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python growing_networks/work/exposures/ex03c_elm.py [--register] [--arms a,b] [--seeds ...]
Resumable: finished (arm, task, seed) triples in results/ex02.jsonl are skipped.
"""
import json, sys, time, argparse
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.dont_write_bytecode = True
import lib, tasks30
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from swarm import protocol

ID = "ex03c-large-random-network"
H = json.load(open(HERE.parent / "taskbank" / "measure_results.json"))
OUT = HERE / "results" / "ex03c.jsonl"

ARMS = {"elm_random_bias": dict()}


def run_all(arms, seeds, tasks):
    done = set()
    if OUT.exists():
        for l in open(OUT):
            r = json.loads(l); done.add((r["arm"], r["task"], r["seed"]))
    f = open(OUT, "a")
    for arm in arms:
        for t in tasks:
            h = H[t]["smallest_hidden"]
            if arm == "lm_hinge_x2":
                h = max(1, 2 * h)
            for s in seeds:
                if (arm, t, s) in done:
                    continue
                cfg = dict(ARMS[arm])
                if arm == "elm_random_bias":
                    n = len(lib.bank.REG[t].questions)
                    r = lib.elm(t, min(n, 600), s, random_bias=True)
                    r.update(exp_incl_checks=r["exp"], flops=0.0, questions_shown=n, max_showings=1.0)
                else:
                    r = lib.learn(t, h, s, time_limit=20.0, **cfg)
                    r.pop("th")
                r.update(arm=arm, task=t, seed=s, questions=r["questions_shown"])
                f.write(json.dumps(r) + "\n"); f.flush()
        print("arm done", arm, time.strftime("%H:%M:%S"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--register", action="store_true")
    ap.add_argument("--arms", default=",".join(ARMS)); ap.add_argument("--seeds", default=",".join(str(i) for i in range(12020,12030)))
    ap.add_argument("--tasks", default=",".join(tasks30.ALL))
    a = ap.parse_args()
    if a.register:
        protocol.register({
            "id": ID, "agent": "exposures",
            "question": "How many showings of each question does a network with as many random hidden neurons (with random biases) as questions need when only its answer layer is fitted, in one least-squares step, and how large is that network?",
            "hypothesis": "With random biases the hidden features are no longer all odd functions of the input, so the one-step fit learns every question of all 30 tasks (at most 600 hidden neurons) with one showing of each question; the cost is a hidden layer as wide as the number of questions, which is many times the hidden neurons of ex02 control networks. ex03b found the zero-bias version learned only 17 of 30 tasks, which I traced to the zero biases.",
            "prediction": {"measure": "learned_tasks_elm", "arm": "elm_random_bias", "is": ">=", "value": 28, "stat": "max"},
            "arms": {"elm_random_bias": "random tanh hidden neurons (as many as questions, at most 600), random biases, direct connections kept, answer layer by least squares"},
            "tasks": tasks30.ALL, "representation": "bank ordered code", "seeds": list(range(12020, 12030)),
            "budget": "one least-squares solve", "command": "OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python growing_networks/work/exposures/ex03c_elm.py",
            "components": {}, "script": "growing_networks/work/exposures/ex03c_elm.py",
            "notes": "Registered after seeing ex03b and diagnosing the rank problem; the biases are the only change."})
        sys.exit(0)
    OUT.parent.mkdir(exist_ok=True)
    run_all(a.arms.split(","), [int(s) for s in a.seeds.split(",")], a.tasks.split(","))
