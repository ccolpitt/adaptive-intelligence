"""exp8.py (op008): the quick test judged with 128 questions instead of 32, on the brackets. Usage: exp8.py <seeds> <out>"""
import sys, os, json, time
sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import exp, op
_run = op.Learner.run
def run(self):
    r = _run(self); r["shared_tasks"] = sum(int(l["shared"]) for l in r["log"]); return r
op.Learner.run = run
exp.ARMS = {"full": {"probe_q": 128}, "q32": {}}
seeds, path = [int(s) for s in sys.argv[1].split(",")], sys.argv[2]
rows = json.load(open(path)) if os.path.exists(path) else {}
for s in seeds:
    if str(s) in rows: continue
    r = exp.one_seed(exp.SETS["brackets"], s); rows[str(s)] = r; json.dump(rows, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    print(s, {a: (v["all_ok"], "%.3g" % v["ledger_total"], v["H"]) for a, v in r["arms"].items()}, "sep %.3g" % r["sep"]["ledger_total"], flush=True)
