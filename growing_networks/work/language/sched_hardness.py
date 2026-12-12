"""How hard is each task alone, with the fixed network rule? 10 seeds, one task, 600 steps allowed."""
import json, sys, numpy as np
from growing_networks.work.language import sched_harness as H, sched_tasks as T
out = {}
for n in T.POOL:
    rs = [H.run_trial(H.seq_pure, (n,), 9000 + s, n_in=3, final=600) for s in range(10)]
    out[n] = dict(name=T.NAMES[n], mastered=float(np.mean([r["all_mastered"] for r in rs])),
                  steps=float(np.median([r["steps"] for r in rs])), hidden=float(np.mean([r["hidden"] for r in rs])))
json.dump(out, open("growing_networks/work/language/sched_hardness.json", "w"), indent=1)
for n, v in sorted(out.items(), key=lambda kv: (-kv[1]["mastered"], kv[1]["steps"])):
    print(f'{v["name"]:12} mastered {v["mastered"]:.1f} steps {v["steps"]:6.0f} hidden {v["hidden"]:.1f}')
