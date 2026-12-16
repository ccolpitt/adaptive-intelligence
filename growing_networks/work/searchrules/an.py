"""Analyse test rows. Usage: an.py <rows.json> [exp id to write result for: sr002]"""
import sys, json, os
sys.dont_write_bytecode = True
import numpy as np
rows = json.load(open(sys.argv[1]))
arms = []; 
for k in rows:
    a = k.split("|")[0]
    if a not in arms: arms.append(a)
def get(a, w, f): return np.array([r[f] for k, r in rows.items() if k.startswith(f"{a}|{w}|")])
M = ["score", "work", "expo", "D_share", "D_tasks", "H_end", "ok"]
def val(a, w, m):
    if m == "work": return np.array([r['work1'] + r['work2'] for k, r in rows.items() if k.startswith(f"{a}|{w}|")])
    if m == "expo": return np.array([r['expo1'] + r['expo2'] for k, r in rows.items() if k.startswith(f"{a}|{w}|")])
    if m == "ok": return np.array([r['ok1'] and r['ok2'] for k, r in rows.items() if k.startswith(f"{a}|{w}|")], float)
    return get(a, w, m)
for w in ("ladder", "bank"):
    print(w, "median over seeds; wins vs hand = share of seeds where score is lower")
    print("arm".ljust(9), *[m.rjust(11) for m in M], "win_vs_hand".rjust(12))
    for a in arms:
        s = val(a, w, "score"); h = val("hand", w, "score")
        print(a.ljust(9), *[("%.4g" % np.median(val(a, w, m))).rjust(11) for m in M], ("%.2f" % np.mean(s < h)).rjust(12))
if len(sys.argv) > 2:
    sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence")
    from swarm import protocol
    res = {"arms": {"found1_minus_hand": {"gain_ladder": list(val("hand", "ladder", "score") - val("found1", "ladder", "score")),
                                          "gain_bank": list(val("hand", "bank", "score") - val("found1", "bank", "score"))},
                    "found1_over_hand": {"work_ratio": list(np.concatenate([val("found1", w, "work") / val("hand", w, "work") for w in ("ladder", "bank")])),
                                         "expo_ratio": list(np.concatenate([val("found1", w, "expo") / val("hand", w, "expo") for w in ("ladder", "bank")]))}}}
    e = protocol.report(sys.argv[2], res, agent="searchrules", notes="medians over 20 seeds 13050-13069; see handoff.md")
    print(sys.argv[2], e["verdict"]); print(json.dumps(e["judge"])[:800])
