"""ex05 (20261216): does a small pull of every weight toward zero (weight decay) lower the share of questions that must be shown? Same as ex04, new starts 12040-12049.

For tasks with a rule, a random share f of the questions is shown (every shown question until every shown question is
right); the rest are held back. Reports held-back accuracy G (share of held-back questions with every answer node right),
the commonest-answer share (baseline: always give the commonest training answer), and whether ALL questions are right.
Learner: set by --method (decided after ex02). Seeds: each seed fixes both the starting weights and which questions are shown.

Run: OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python growing_networks/work/exposures/ex05_decay.py [--register] [--seeds ...]
"""
import json, sys, time, argparse, math, statistics
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.dont_write_bytecode = True
import torch, numpy as np
import lib
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from swarm import protocol

ID = "ex05-weight-decay-fewer-questions"
H = json.load(open(HERE.parent / "taskbank" / "measure_results.json"))
TASKS = ["n_less", "lit_less", "half6", "majority5", "n_equal", "n_compare", "n_add_check"]
FRACTIONS = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
OUT = HERE / "results" / "ex05.jsonl"
METHODS = {"lm_hinge_decay0.001": dict(method="lm", loss="hinge", decay=0.001), "lm_hinge_decay0.01": dict(method="lm", loss="hinge", decay=0.01), "lm_hinge_decay0.1": dict(method="lm", loss="hinge", decay=0.1)}


def run_all(seeds, method, hidden_extra):
    done = set()
    if OUT.exists():
        for l in open(OUT):
            r = json.loads(l); done.add((r["method"], r["task"], r["frac"], r["seed"]))
    f = open(OUT, "a")
    for t in TASKS:
        x, y = lib.encode(t)
        N = len(x)
        h = H[t]["smallest_hidden"] + hidden_extra
        # commonest-answer baseline works on the answer vector as a whole
        for frac in FRACTIONS:
            for s in seeds:
                if (method, t, frac, s) in done:
                    continue
                g = np.random.default_rng(s * 1000 + int(frac * 100))
                k = max(2, int(round(frac * N)))
                idx = np.sort(g.choice(N, k, replace=False))
                held = np.setdiff1d(np.arange(N), idx)
                r = lib.learn(t, h, s, train_idx=idx, time_limit=20.0, **METHODS[method])
                th = r.pop("th")
                net = lib.Net(x.shape[1], y.shape[1], h)
                with torch.no_grad():
                    right = ((net.forward(th, x) > 0) == (y > 0)).all(dim=1).numpy()
                keys = [tuple(row) for row in (y[idx] > 0).int().numpy()]
                common = max(set(keys), key=keys.count)
                hk = [tuple(row) for row in (y[held] > 0).int().numpy()]
                base = float(np.mean([kk == common for kk in hk])) if len(held) else 1.0
                r.update(method=method, task=t, frac=frac, seed=s, questions=N, shown=int(k), hidden=h,
                         held_right=float(right[held].mean()) if len(held) else 1.0, common_share=base,
                         everything_right=bool(right.all()))
                f.write(json.dumps(r) + "\n"); f.flush()
        print("task done", t, time.strftime("%H:%M:%S"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--register", action="store_true")
    ap.add_argument("--seeds", default=",".join(str(s) for s in range(12040, 12050)))
    ap.add_argument("--method", default="adam"); ap.add_argument("--hidden_extra", type=int, default=0)
    a = ap.parse_args()
    if a.register:
        protocol.register({
            "id": ID, "agent": "exposures",
            "question": "Does pulling every weight a little toward zero (weight decay, strength per question 0.001, 0.01 or 0.1) lower the smallest share of questions that must be shown for every question to be right, on the 7 comparison and check tasks of ex04?",
            "hypothesis": "In ex04 the networks learned the shown questions with whatever weights fit first, which on n_less (a linear rule in the ordered code) gave 0.95 of held-back questions right with half shown but every question right only at 0.9 shown. A pull toward small weights prefers the simplest rule consistent with the shown questions, which for n_less, lit_less and half6 is the true rule, so every question should be right with at most half the questions shown.",
            "prediction": {"all": [
                {"measure": "frac_needed_n_less_best_decay", "arm": "decay", "is": "<=", "value": 0.5, "stat": "median"},
                {"measure": "frac_needed_lit_less_best_decay", "arm": "decay", "is": "<=", "value": 0.5, "stat": "median"}]},
            "arms": {k: str(v) for k, v in METHODS.items()},
            "tasks": TASKS, "representation": "bank ordered code", "seeds": list(range(12040, 12050)),
            "budget": "3000 showings of each shown question or 20 s per run; hidden size from measure_results.json",
            "command": "OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python growing_networks/work/exposures/ex05_decay.py --method lm_hinge_decay0.01",
            "components": {}, "script": "growing_networks/work/exposures/ex05_decay.py",
            "notes": "Chosen after seeing ex04, whose results suggested the idea. Registered before any run of ex05. frac_needed = smallest share on the list [0.1,0.2,0.3,0.5,0.7,0.9] with >=8 of 10 starts right on every question; the best decay strength per task is reported (a tuning choice made on the same starts, so optimistic)."})
        sys.exit(0)
    OUT.parent.mkdir(exist_ok=True)
    run_all([int(s) for s in a.seeds.split(",")], a.method, a.hidden_extra)
