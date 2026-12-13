"""Write the results of a registered experiment: rep2.py EXPID LO HI notes... ; arms are all files for seeds LO..HI-1, named <arm>_<n>."""
import sys, json, glob, os
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol, bill1
from bill1 import rows
exp, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); notes = sys.argv[4] if len(sys.argv) > 4 else ""
bill1.SEEDS[:] = [lo, hi]
arms = {}
for f in sorted(glob.glob(str(bill1.R / "c_ops_*_*.jsonl"))):
    name = os.path.basename(f)[len("c_ops_"):-len(".jsonl")]; n, arm = name.split("_", 1)
    rs = rows(int(n), arm)
    if len(rs) < 3: continue
    arms[f"{arm}_{n}"] = dict(compute=[r["compute"] for r in rs], slips=[r["slips"] for r in rs], all_right=[1.0 if r["ok"] else 0.0 for r in rs], ratio=[r["ratio"] for r in rs], last_stage_steps=[r["stages"][-1]["steps"] for r in rs], late_over_mid=[(r["stages"][-1]["compute"] / max(1, r["stages"][len(r["stages"]) // 2 - 1]["compute"])) for r in rs])
e = protocol.report(exp, {"arms": arms}, notes=notes, agent="scaling")
print(e["verdict"], json.dumps(e["judge"])[:600])
