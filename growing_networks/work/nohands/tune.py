import sys, time, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onenet import *
from nh_tasks import *
# usage: tune.py kind n seed 'json hp'
kind, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); hp = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
if kind == "brackets": tasks, D, nout = bracket_tasks()
else: tasks, D, nout = truth_tasks(kind, n, seed)
L = Learner(tasks, D, len(tasks), nout, seed, hp); r = L.run()
print(kind, n, seed, hp, "ok", r["all_ok"], "H", r["H"], "steps", r["steps"], f"ledger {r['ledger']:.3g}", f"{r['seconds']:.1f}s", flush=True)
