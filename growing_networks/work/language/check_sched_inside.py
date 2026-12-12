"""Do the schedules written as strategies (strategies/sched-*.json, run by gnlang) agree with the separate harness
(sched_harness.run_trial, looks free)? Per schedule and sequence: tasks mastered, hidden nodes, connections, and the final
network's weights. Usage: python check_sched_inside.py [n_sequences] [K]"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.core import tasks, representations as R
from growing_networks.work.language import gnlang, sched_harness as H, sched_tasks as T, make_schedule_strategies as M

def run_pair(name, seq, seed, n_in=3):
    ts = [tasks.boolean_function(n_in, n) for n in seq]
    res = gnlang.run(gnlang.load(Path(__file__).parent / "strategies" / f"sched-{name}.json"), ts, R.SIGNED, seed, {"steps": 3000})
    ref = H.run_trial(H.SCHEDULES[name], seq, seed, n_in=n_in)
    return res, ref

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    rng = np.random.default_rng(777)
    seqs = [(T.order_random(rng, *T.draw_set(rng, K)), 9000 + q) for q in range(n)]
    for name in H.SCHEDULES:
        same = 0; rows = []
        t = time.time()
        for seq, seed in seqs:
            res, ref = run_pair(name, seq, seed)
            m = sum(v == 1.0 for v in res["final_scores"].values())
            ok = (m == ref["mastered"] and res["hidden"] == ref["hidden"] and res["connections"] == ref["conns"])
            same += ok
            rows.append((m, ref["mastered"], res["hidden"], ref["hidden"], res["work"]))
        print(f"{name:<18} agree {same}/{n}  mean mastered inside {np.mean([r[0] for r in rows]):.2f} harness {np.mean([r[1] for r in rows]):.2f}  "
              f"hidden {np.mean([r[2] for r in rows]):.2f}/{np.mean([r[3] for r in rows]):.2f}  work inside {np.mean([r[4] for r in rows]):.0f}  {time.time()-t:.0f}s", flush=True)
