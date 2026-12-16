"""ex04 (20261216): how few DIFFERENT questions must be shown before every question, shown or not, is answered right?

For tasks with a rule, a random share f of the questions is shown (every shown question until every shown question is
right); the rest are held back. Reports held-back accuracy G (share of held-back questions with every answer node right),
the commonest-answer share (baseline: always give the commonest training answer), and whether ALL questions are right.
Learner: set by --method (decided after ex02). Seeds: each seed fixes both the starting weights and which questions are shown.

Run: OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python growing_networks/work/exposures/ex04_fewer_questions.py [--register] [--seeds ...]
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

ID = "ex04-different-questions-shown"
H = json.load(open(HERE.parent / "taskbank" / "measure_results.json"))
TASKS = ["n_less", "lit_less", "half6", "majority5", "n_equal", "n_compare", "n_add_check", "n_add", "add3", "count5", "parity6"]
FRACTIONS = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
OUT = HERE / "results" / "ex04.jsonl"
METHODS = {"adam": dict(), "lm_hinge": dict(method="lm", loss="hinge"), "lbfgs": dict(method="lbfgs")}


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
    ap.add_argument("--seeds", default=",".join(str(s) for s in range(12030, 12040)))
    ap.add_argument("--method", default="adam"); ap.add_argument("--hidden_extra", type=int, default=0)
    a = ap.parse_args()
    if a.register:
        protocol.register({
            "id": ID, "agent": "exposures",
            "question": "For tasks with a rule, what is the smallest share of the questions that must be shown for every question, shown or not, to be answered right, and how does held-back accuracy fall as the share shown falls?",
            "hypothesis": "Comparison tasks written with the ordered code (n_less, lit_less, n_equal, n_compare) have a short rule that a no-hidden-neuron network can hold, so about a third of the questions shown is enough for every question to be right; sums (n_add, add3, n_add_check) and parity are not: held-back accuracy stays near the commonest-answer share until almost all questions are shown. Resting on finding P6 (0.7 of held-back sums right with a third held back) and the measure_results sizes.",
            "prediction": {"all": [
                {"measure": "frac_needed_n_less", "arm": "rule_comparisons", "is": "<=", "value": 0.5, "stat": "median"},
                {"measure": "held_right_at_0p5_add3", "arm": "sums", "is": "<", "value": 0.9, "stat": "median"},
                {"measure": "held_right_at_0p5_parity6", "arm": "parity", "is": "<", "value": 0.7, "stat": "median"}]},
            "arms": {"fractions_shown": str(FRACTIONS)},
            "tasks": TASKS, "representation": "bank ordered code", "seeds": list(range(12030, 12040)),
            "budget": "3000 showings of each shown question or 20 s per run; hidden size from measure_results.json",
            "command": "OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python growing_networks/work/exposures/ex04_fewer_questions.py --method " + a.method,
            "components": {}, "script": "growing_networks/work/exposures/ex04_fewer_questions.py",
            "notes": "frac_needed = smallest share on the list for which at least 8 of 10 starts answered every question right. Registered before any result of this experiment."})
        sys.exit(0)
    OUT.parent.mkdir(exist_ok=True)
    run_all([int(s) for s in a.seeds.split(",")], a.method, a.hidden_extra)
