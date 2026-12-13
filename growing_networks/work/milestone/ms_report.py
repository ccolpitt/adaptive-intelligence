import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "swarm"))
import numpy as np, protocol
R = [json.loads(l) for l in open(os.path.join(HERE, "ms_extra_rows.jsonl"))] + [json.loads(l) for l in open(os.path.join(HERE, "ms_final_rows.jsonl"))]
by = {}
for r in R: by.setdefault(r["arm"], {})[r["seed"]] = r
S = list(range(200, 210)); N4 = ["B1", "B2", "B3", "B4"]
sep = [sum(by[f"sepC|{n}"][s]["compute"] for n in N4) for s in S]
base = float(np.median(sep))
main = by["shared_sequence"]
res1 = {"arms": {
    "separate": {"compute": sep, "all_four_right": [float(all(by[f"sepC|{n}"][s]["ok"] for n in N4)) for s in S]},
    "shared_sequence": {"compute": [main[s]["compute"] for s in S], "ratio_compute": [main[s]["compute"] / base for s in S],
                        "all_four_right": [float(main[s]["all_ok"]) for s in S]}}}
last = lambda arm: [by[arm][s]["stages"][-1]["steps"] for s in S]
res2 = {"arms": {
    "shared_sequence": {"last_stage_steps": last("shared_sequence"), "compute": [main[s]["compute"] for s in S]},
    "shuffled_earlier": {"last_stage_steps": last("shuffled_earlier"), "compute": [by["shuffled_earlier"][s]["compute"] for s in S]},
    "reversed": {"compute": [by["reversed"][s]["compute"] for s in S]},
    "together": {"compute": [by["together"][s]["compute"] for s in S]},
    "same_size_alone": {"compute": [sum(by[f"alone_sharedsize|{n}"][s]["compute"] for n in N4) for s in S]},
    "separate": {"compute": sep}}}
res3 = {"arms": {"shared_sequence": {"compute": [main[s]["compute"] for s in S]}}}
for a in ["lazy", "lazy_old1", "lazy_test25", "old1", "test25", "lazy_lrx2"]:
    res3["arms"][a] = {"compute": [by[a][s]["compute"] for s in S], "all_four_right": [float(by[a][s]["all_ok"]) for s in S]}
res4 = {"arms": {a: {"steps": [by[a][s]["steps"] for s in S]} for a in ["warm_shuffled", "warm_real"]}}
res4["arms"]["alone_sharedsize|B4"] = {"steps": [by["alone_sharedsize|B4"][s]["steps"] for s in S]}
notes = {
 "ms001-milestone-bill-b1-b4": "Sizes chosen on seeds 100-109 (separate: cheapest of sizes with >=8/10; shared: 44). Measured on seeds 200-209. Compute = multiply-adds: training step 3*C*questions, test C*questions.",
 "ms002-milestone-controls": "Shuffled-earlier arm could not learn B3 with B1 and B2 shuffled and retained in 8000 steps in any run (memorising random answers is harder than the real tasks), so last_stage_steps is the cap 8000; it is not a clean warm-start control (see ms004).",
 "ms003-cheaper-lessons": "lazy 0.87 of main paired median; exploratory variants reported in handoff.",
 "ms004-warm-start-versus-reuse": "Shuffled pretraining did not reach all-right in 3000 steps in any run, so the control is weak; it made B4 slower than a fresh network, not faster."}
for i, r in [("ms001-milestone-bill-b1-b4", res1), ("ms002-milestone-controls", res2), ("ms003-cheaper-lessons", res3), ("ms004-warm-start-versus-reuse", res4)]:
    e = protocol.report(i, r, notes=notes[i], agent="milestone")
    print(i, e.get("verdict") if isinstance(e, dict) else e)
