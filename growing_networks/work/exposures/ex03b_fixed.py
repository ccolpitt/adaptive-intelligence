"""ex03b (20261216): rerun of two ex03 arms after fixing a bug in lib.py: the least-squares solver default (gelsy) returned wrong answers when the matrix lost rank; now driver gelsd.

Control = the bank's learner (Adam 0.03, binary cross-entropy, ordered code, default start, smallest hidden size
found by measure.py), in float64, checked after every step. Each other arm changes ONE thing.
Seeds 12010-12014 (5 starts). 30 tasks (tasks30.py). A run is 'not learned' after 3000 showings of each question,
or 20 seconds.

Run: OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python growing_networks/work/exposures/ex03b_fixed.py [--register] [--arms a,b] [--seeds ...]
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

ID = "ex03b-lined-and-large-fixed"
H = json.load(open(HERE.parent / "taskbank" / "measure_results.json"))
OUT = HERE / "results" / "ex03b.jsonl"

ARMS = {
    "lm_hinge_lined": dict(method="lm", loss="hinge", init="lined"),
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
            "question": "With the least-squares solver fixed, does lining up the first hidden weights with the remaining error (finding O2) lower the showings of each question below plain Levenberg-Marquardt with hinge loss (median 3 easy, 24 middle, 33 hard in ex03)? And how many showings does a network with as many random hidden neurons as questions, solved in one least-squares step, need?",
            "hypothesis": "Lining up does not lower showings further, because its own training of candidate neurons is counted as showings (it was 156 and 278 median showings for middle and hard tasks in ex03, partly from the solver bug); the large random network learns every task with about one showing of each question, but with many times the hidden neurons.",
            "prediction": {"all": [
                {"measure": "median_ratio_showings", "arm": "lm_hinge_lined", "is": ">=", "value": 1.0, "stat": "median"},
                {"measure": "learned_tasks_elm", "arm": "elm_hidden_N", "is": ">=", "value": 28, "stat": "max"}]},
            "arms": {k: str(v) for k, v in ARMS.items()},
            "tasks": tasks30.ALL, "representation": "bank ordered code", "seeds": list(range(12020, 12030)),
            "budget": "3000 showings of each question or 20 seconds per run",
            "command": "OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python growing_networks/work/exposures/ex03b_fixed.py",
            "components": {}, "script": "growing_networks/work/exposures/ex03b_fixed.py",
            "notes": "A bug found while reading ex03: lined and elm arms used torch.linalg.lstsq's default driver, which returns wrong answers on rank-deficient matrices. ex03 results for those two arms stay on record as buggy."})
        sys.exit(0)
    OUT.parent.mkdir(exist_ok=True)
    run_all(a.arms.split(","), [int(s) for s in a.seeds.split(",")], a.tasks.split(","))
