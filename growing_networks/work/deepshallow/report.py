import sys, json, os
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm"); import protocol
HERE = os.path.dirname(os.path.abspath(__file__))
which = sys.argv[1]
ids = {"ds01": "ds01-kinds-of-learning-by-rule-of-teaching", "ds03": "ds03-answer-range-and-lock-for-durability", "ds04": "ds04-early-sign-and-confirmation"}
s = json.load(open(os.path.join(HERE, "results", which + "_summary.json")))
notes = open(os.path.join(HERE, "notes_" + which + ".txt")).read() if os.path.exists(os.path.join(HERE, "notes_" + which + ".txt")) else ""
res = {"arms": s["arms"]}
if which == "ds04":
    sig = json.load(open(os.path.join(HERE, "results", "signal_summary.json")))["test"]
    res["arms"]["all"] = {"rho_all_runs_best_signal_vs_G_excess": [max(v[0] for v in sig.values())], "median_abs_rho_within_rule": [sorted(v[1] for v in sig.values())[len(sig) // 2]]}
r = protocol.report(ids[which], res, notes=notes, agent="deepshallow")
print(r["verdict"], json.dumps(r["judge"], default=str)[:1800])
