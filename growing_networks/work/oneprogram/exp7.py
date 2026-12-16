"""exp7.py (op007): diagnostics of the full program (which tasks share, quick-test losses, slips) and durability with no practice
(arm no_practice_newonly: no practice, and a task counts as learned when its own questions are right). Usage: exp7.py <set> <seeds> <out>"""
import sys, os, json
sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import op, exp
which, seeds, path = sys.argv[1], [int(s) for s in sys.argv[2].split(",")], sys.argv[3]
rows = json.load(open(path)) if os.path.exists(path) else {}
for s in seeds:
    if str(s) in rows: continue
    tasks, D, K, vocab = op.build_menu(exp.SETS[which]); V = len(vocab); r = {}
    for arm, hp in (("full", {}), ("no_practice_newonly", {"n_old": 0, "old_check": False}), ("never_share_newonly", {"share": "never", "n_old": 0, "old_check": False})):
        L = op.Learner(tasks, D, K, V, s, hp); x = L.run()
        r[arm] = dict(all_ok=x["all_ok"], final=x["final"], parked=x["parked"], log=x["log"], expo=x["expo"], ledger=x["ledger_total"], H=x["H"])
    rows[str(s)] = r; json.dump(rows, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    print(which, s, {a: (v["all_ok"], round(sum(v["final"].values()) / len(v["final"]), 2)) for a, v in r.items()}, flush=True)
