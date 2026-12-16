"""ex02 (20261216): what lowers the showings of each question for a task learned alone? One change at a time.

Control = the bank's learner (Adam 0.03, binary cross-entropy, ordered code, default start, smallest hidden size
found by measure.py), in float64, checked after every step. Each other arm changes ONE thing.
Seeds 12010-12014 (5 starts). 30 tasks (tasks30.py). A run is 'not learned' after 3000 showings of each question,
or 20 seconds.

Run: OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python growing_networks/work/exposures/ex02_levers.py [--register] [--arms a,b] [--seeds ...]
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

ID = "ex02-levers-one-at-a-time"
H = json.load(open(HERE.parent / "taskbank" / "measure_results.json"))
OUT = HERE / "results" / "ex02.jsonl"

ARMS = {
    "control": dict(),
    "lr0.01": dict(lr=0.01), "lr0.1": dict(lr=0.1), "lr0.3": dict(lr=0.3), "lr1.0": dict(lr=1.0),
    "gd_linesearch": dict(method="gdls"),
    "lbfgs": dict(method="lbfgs"),
    "lm_mse": dict(method="lm", loss="mse"),
    "lm_hinge": dict(method="lm", loss="hinge"),
    "loss_mse": dict(loss="mse"), "loss_hinge": dict(loss="hinge"),
    "init_small": dict(init_scale=0.2), "init_large": dict(init_scale=2.0), "init_lined": dict(init="lined"),
    "code_scalar": dict(code="scalar"), "code_onehot": dict(code="onehot"),
    "only_wrong": dict(only_wrong=True),
    "hidden_x2": dict(),    # hidden size doubled (min 1)
}


def run_all(arms, seeds, tasks):
    done = set()
    if OUT.exists():
        for l in open(OUT):
            r = json.loads(l); done.add((r["arm"], r["task"], r["seed"]))
    f = open(OUT, "a")
    for arm in arms:
        for t in tasks:
            h = H[t]["smallest_hidden"]
            if arm == "hidden_x2":
                h = max(1, 2 * h)
            for s in seeds:
                if (arm, t, s) in done:
                    continue
                cfg = dict(ARMS[arm])
                r = lib.learn(t, h, s, time_limit=20.0, **cfg)
                r.pop("th")
                r.update(arm=arm, task=t, seed=s, questions=r["questions_shown"])
                f.write(json.dumps(r) + "\n"); f.flush()
        print("arm done", arm, time.strftime("%H:%M:%S"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--register", action="store_true")
    ap.add_argument("--arms", default=",".join(ARMS)); ap.add_argument("--seeds", default="12010,12011,12012,12013,12014")
    ap.add_argument("--tasks", default=",".join(tasks30.ALL))
    a = ap.parse_args()
    if a.register:
        protocol.register({
            "id": ID, "agent": "exposures",
            "question": "Which single change lowers the showings of each question needed to learn a task alone: the step size, the method that takes the step (plain steps with a search along the step, L-BFGS, Levenberg-Marquardt), the loss, the first weights, how a number is shown, or showing only questions still wrong?",
            "hypothesis": "The networks are tiny and the tasks are noise-free, so a method that uses curvature (Levenberg-Marquardt with a squared hinge loss, L-BFGS) needs far fewer showings than Adam at rate 0.03, because Adam's fixed small steps are the slow part. Resting on a pilot of 4 tasks with one start (seed 12999, same code) in which L-BFGS and Levenberg-Marquardt needed 2 to 10 times fewer showings on 3 of 4 tasks, and on the finding O2 that lined-up first weights help a new neuron.",
            "prediction": {"all": [
                {"measure": "median_ratio_showings", "arm": "lm_hinge", "is": "<", "value": 0.3, "stat": "median"},
                {"measure": "median_ratio_showings", "arm": "lbfgs", "is": "<", "value": 0.6, "stat": "median"},
                {"measure": "median_ratio_showings", "arm": "lr0.3", "is": "<", "value": 0.5, "stat": "median"},
                {"measure": "median_ratio_showings", "arm": "init_lined", "is": ">=", "value": 0.8, "stat": "median"},
                {"measure": "median_ratio_showings", "arm": "code_scalar", "is": ">", "value": 1.0, "stat": "median"},
                {"measure": "median_ratio_exposures_incl_checks", "arm": "only_wrong", "is": ">", "value": 1.0, "stat": "median"}]},
            "arms": {k: str(v) for k, v in ARMS.items()},
            "tasks": tasks30.ALL, "representation": "bank ordered code unless the arm says otherwise",
            "seeds": [12010, 12011, 12012, 12013, 12014],
            "budget": "3000 showings of each question or 20 seconds per run; hidden size = smallest from measure_results.json (twice that in hidden_x2)",
            "command": "OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python growing_networks/work/exposures/ex02_levers.py",
            "components": {}, "script": "growing_networks/work/exposures/ex02_levers.py",
            "notes": "Prediction written after a 4-task, 1-start pilot (seed 12999) used only to debug the code. The measure per arm is the median over tasks of (arm median showings over 5 starts / control median showings); a task the arm does not learn counts as infinity."})
        sys.exit(0)
    OUT.parent.mkdir(exist_ok=True)
    run_all(a.arms.split(","), [int(s) for s in a.seeds.split(",")], a.tasks.split(","))
