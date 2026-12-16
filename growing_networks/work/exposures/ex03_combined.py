"""ex03 (20261216): the levers of ex02 combined, on fresh starts (12020-12029). Tuned on ex02 seeds first.

Control = the bank's learner (Adam 0.03, binary cross-entropy, ordered code, default start, smallest hidden size
found by measure.py), in float64, checked after every step. Each other arm changes ONE thing.
Seeds 12010-12014 (5 starts). 30 tasks (tasks30.py). A run is 'not learned' after 3000 showings of each question,
or 20 seconds.

Run: OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python growing_networks/work/exposures/ex03_combined.py [--register] [--arms a,b] [--seeds ...]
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

ID = "ex03-combined-levers"
H = json.load(open(HERE.parent / "taskbank" / "measure_results.json"))
OUT = HERE / "results" / "ex03.jsonl"

ARMS = {
    "control": dict(),
    "lm_hinge": dict(method="lm", loss="hinge"),
    "lm_hinge_small": dict(method="lm", loss="hinge", init_scale=0.2),
    "lm_hinge_lined": dict(method="lm", loss="hinge", init="lined"),
    "lm_hinge_x2": dict(method="lm", loss="hinge"),          # hidden size doubled
    "adam_wrong_lr0.1": dict(lr=0.1, only_wrong=True),
    "adam_wrong_lr0.3": dict(lr=0.3, only_wrong=True),
    "adam_wrong_hinge": dict(loss="hinge", only_wrong=True),
    "elm_hidden_N": dict(),                                    # random hidden neurons (as many as questions), one least-squares solve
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
            if arm == "lm_hinge_x2":
                h = max(1, 2 * h)
            for s in seeds:
                if (arm, t, s) in done:
                    continue
                cfg = dict(ARMS[arm])
                if arm == "elm_hidden_N":
                    n = len(lib.bank.REG[t].questions)
                    r = lib.elm(t, min(n, 600), s)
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
            "question": "Combined, how few showings of each question does a learner need on the 30 tasks, on random starts not used for choosing the levers?",
            "hypothesis": "Levenberg-Marquardt with a squared hinge loss (the lever that cut median showings to 0.076 of control in ex02, which was tuned on seeds 12010-12014) keeps most of that cut on new starts and brings the 12 easiest tasks to 20 or fewer showings of each question; showing only the still-wrong questions with Adam is the next best lever (0.185 of control). A network with as many random hidden neurons as questions and one least-squares solve needs about one showing but is far larger.",
            "prediction": {"all": [
                {"measure": "median_showings_easy", "arm": "lm_hinge", "is": "<=", "value": 20, "stat": "median"},
                {"measure": "median_showings_middle", "arm": "lm_hinge", "is": "<=", "value": 60, "stat": "median"},
                {"measure": "median_ratio_showings", "arm": "lm_hinge", "is": "<", "value": 0.2, "stat": "median"},
                {"measure": "median_ratio_showings", "arm": "adam_wrong_lr0.3", "is": "<", "value": 0.2, "stat": "median"}]},
            "arms": {k: str(v) for k, v in ARMS.items()},
            "tasks": tasks30.ALL, "representation": "bank ordered code", "seeds": list(range(12020, 12030)),
            "budget": "3000 showings of each question or 20 seconds per run",
            "command": "OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python growing_networks/work/exposures/ex03_combined.py",
            "components": {}, "script": "growing_networks/work/exposures/ex03_combined.py",
            "notes": "Arms chosen after ex02 (seeds 12010-12014), so the levers were tuned on other starts than these. Registered before any run on seeds 12020-12029."})
        sys.exit(0)
    OUT.parent.mkdir(exist_ok=True)
    run_all(a.arms.split(","), [int(s) for s in a.seeds.split(",")], a.tasks.split(","))
