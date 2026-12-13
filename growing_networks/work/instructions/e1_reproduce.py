"""i001: independent reproduction of round four's s009 (26 of 32 logic combinations trained, 6 held back, zero-shot).
Run: taskset -c 11 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python growing_networks/work/instructions/e1_reproduce.py [--seeds 0-9]"""
import sys, json, time, statistics as st
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import inst
OUT = HERE / "e1_runs.jsonl"
ARMS = [("input", True), ("direct", False), ("direct", True)]
if __name__ == "__main__":
    seeds = range(10); done = set()
    if OUT.exists(): done = {(r["arm"], r["hard"], r["seed"]) for r in map(json.loads, OUT.read_text().splitlines())}
    tasks = inst.logic_family(inst.BASES3, 3, False, 7)
    for arm, hard in ARMS:
        for s in seeds:
            if (arm, hard, s) in done: continue
            ho, tr = inst.split(tasks, 6, s)
            r, *_ = inst.run_zero_shot(arm, tr, ho, s, hard_gate=hard)
            r["hard"] = hard
            with OUT.open("a") as f: f.write(json.dumps(r) + "\n")
    rs = list(map(json.loads, OUT.read_text().splitlines()))
    print("arm hard n  train_learned heldout_acc exact_of_6 maj nn compute memory")
    for arm, hard in ARMS:
        q = [r for r in rs if r["arm"] == arm and r["hard"] == hard]
        print(arm, hard, len(q), *(round(st.mean(r[k] for r in q), 3) for k in ("train_learned", "heldout_acc", "heldout_exact", "maj", "nn", "compute", "memory")))
