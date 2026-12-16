import sys, json, statistics as st
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
R = json.load(open("/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/oneprogram/rows8_brackets.json")); ks = sorted(R)
arms = {}
for a in ("full", "q32"):
    arms[a] = dict(shared_tasks=[R[k]["arms"][a]["shared_tasks"] for k in ks], all_right=[float(R[k]["arms"][a]["all_ok"]) for k in ks],
                   learn_ratio_formula=[R[k]["arms"][a]["ledger_total"] / R[k]["sep"]["ledger_total"] for k in ks],
                   learn_ratio_seconds=[R[k]["arms"][a]["seconds"] / R[k]["sep"]["seconds"] for k in ks], H=[R[k]["arms"][a]["H"] for k in ks])
for a, d in arms.items(): print(a, {k: (round(st.median(v), 3), round(min(v), 3), round(max(v), 3)) for k, v in d.items()}, d["shared_tasks"])
if "--post" in sys.argv:
    e = protocol.report("op008-quick-test-128-questions", {"arms": arms}, notes="rows8_brackets.json. exp8.py was patched after registration (before any result) to record the number of shared tasks; a first start was stopped at once for that.", agent="oneprogram"); print(e["verdict"], e["judge"])
