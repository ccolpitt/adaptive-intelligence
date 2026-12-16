"""Analyse final_rows.json (seeds 13070-13099): writes the results of sr003 and sr004. Usage: final.py <write|show>"""
import sys, json, os
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence")
import numpy as np
rows = json.load(open(os.path.join(HERE, "final_rows.json")))
def v(a, w, f):
    out = []
    for k, r in rows.items():
        if k.startswith(f"{a}|{w}|"):
            out.append(r['work1'] + r['work2'] if f == 'work' else r['expo1'] + r['expo2'] if f == 'expo' else r[f])
    return np.array(out, float)
arms = []
for k in rows:
    a = k.split("|")[0]
    if a not in arms: arms.append(a)
M = ["score", "work", "expo", "D_share", "D_tasks", "H_end"]
for w in ("ladder", "bank"):
    print(w); print("arm".ljust(12), *[m.rjust(11) for m in M], "win_vs_hand")
    for a in arms:
        print(a.ljust(12), *[("%.4g" % np.median(v(a, w, m))).rjust(11) for m in M], "%.2f" % np.mean(v(a, w, "score") < v("hand", w, "score")))
if sys.argv[1] == "write":
    from swarm import protocol
    r3 = {"arms": {"mem1_over_found1": {"H_ratio": list(np.concatenate([v("mem1", w, "H_end") / v("found1", w, "H_end") for w in ("ladder", "bank")]))},
                   "mem1_over_hand": {"expo_ratio": list(np.concatenate([v("mem1", w, "expo") / v("hand", w, "expo") for w in ("ladder", "bank")]))}}}
    e = protocol.report("sr003-memory-priced-search", r3, agent="searchrules", notes="30 seeds 13070-13099, ratios per seed and set pooled"); print("sr003", e["verdict"], json.dumps(e["judge"])[:500])
    r4 = {"arms": {"cap90": {f"capped_gain_minus_half_{w}": list((v("hand", w, "score") - v("found1cap90", w, "score")) - 0.5 * (v("hand", w, "score") - v("found1", w, "score"))) for w in ("ladder", "bank")}}}
    e = protocol.report("sr004-spare-room-hypothesis", r4, agent="searchrules", notes="30 seeds 13070-13099"); print("sr004", e["verdict"], json.dumps(e["judge"])[:500])
