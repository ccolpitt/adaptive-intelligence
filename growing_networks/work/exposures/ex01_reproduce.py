"""ex01 (20261216): reproduce today's figures with the bank's own measure on the 30 tasks, new random starts.

Hypothesis: the bank's measure (growing_networks/work/taskbank/measure.py: Adam rate 0.03, binary cross-entropy,
ordered input code, full batch, check every 10 steps, network of the smallest size it found) gives, on random starts
12000-12004, median showings of each question close to the figures in measure_results.json.
Exposure counted: one step shows every question once, so showings of each question = steps; total exposures = steps
times the number of questions.

Run: OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python growing_networks/work/exposures/ex01_reproduce.py [--register] [--seeds a,b,...]
"""
import json, sys, time, argparse
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.dont_write_bytecode = True
import numpy as np, torch
import lib, tasks30
sys.path.insert(0, str(HERE.parents[0] / "taskbank"))
import measure
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from swarm import protocol

ID = "ex01-reproduce-measure"
H = json.load(open(HERE.parent / "taskbank" / "measure_results.json"))


def run(seeds, out):
    res = {}
    for t in tasks30.ALL:
        xa, ya = lib.bank.arrays(t)
        x, y = torch.tensor(xa, dtype=torch.float32), torch.tensor(ya, dtype=torch.float32)
        h = H[t]["smallest_hidden"]
        steps = [measure.learn(x, y, h, s) for s in seeds]
        ok = [s for s in steps if s is not None]
        res[t] = {"hidden": h, "questions": len(x), "learned_of_%d" % len(seeds): len(ok), "steps": steps,
                  "median_steps": float(np.median(ok)) if ok else None, "registered_median": H[t]["median_steps"]}
        print(t, res[t]["median_steps"], H[t]["median_steps"], flush=True)
        json.dump(res, open(out, "w"))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--register", action="store_true")
    ap.add_argument("--seeds", default="12000,12001,12002,12003,12004")
    ap.add_argument("--out", default=str(HERE / "results" / "ex01.json"))
    a = ap.parse_args()
    if a.register:
        protocol.register({
            "id": ID, "agent": "exposures",
            "question": "Does the bank's own measure, on new random starts, give the same showings-of-each-question figures as today's record, on the 30 chosen tasks?",
            "hypothesis": "Yes: the median steps (= showings of each question) per task is within a factor of 1.5 of measure_results.json for at least 24 of 30 tasks, because the measure is a fixed procedure and these tasks are small. Resting on the taskbank agent's measure (round eleven).",
            "prediction": {"all": [
                {"measure": "ratio_new_to_registered", "arm": "reproduce", "is": "<", "value": 1.5, "stat": "median"},
                {"measure": "ratio_new_to_registered", "arm": "reproduce", "is": ">", "value": 0.67, "stat": "median"},
                {"measure": "tasks_outside_factor_1p5", "arm": "reproduce", "is": "<=", "value": 6, "stat": "max"}]},
            "arms": {"reproduce": "measure.py's learner, hidden size = smallest found there, Adam 0.03, BCE, ordered code"},
            "tasks": tasks30.ALL, "representation": "bank ordered code", "seeds": [12000, 12001, 12002, 12003, 12004],
            "budget": "3000 steps, check every 10 steps", "command": "OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python growing_networks/work/exposures/ex01_reproduce.py --seeds 12000,12001,12002,12003,12004",
            "components": {}, "script": "growing_networks/work/exposures/ex01_reproduce.py",
            "notes": "Prediction written before the run; no tuning was done for this experiment."})
        sys.exit(0)
    t0 = time.time()
    seeds = [int(s) for s in a.seeds.split(",")]
    Path(a.out).parent.mkdir(exist_ok=True)
    res = run(seeds, a.out)
    ratios = [r["median_steps"] / r["registered_median"] for r in res.values() if r["median_steps"]]
    out = {"arms": {"reproduce": {"ratio_new_to_registered": ratios,
                                 "tasks_outside_factor_1p5": [sum(1 for r in ratios if r > 1.5 or r < 0.67) + sum(1 for r in res.values() if not r["median_steps"])]}}}
    json.dump(out, open(a.out + ".judge.json", "w"))
    print("secs", time.time() - t0, out)
