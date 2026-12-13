import sys, json, numpy as np
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
from pathlib import Path
R = Path(__file__).resolve().parent / "res"
rows = lambda f: [json.loads(l) for l in open(R / f)]
arms = {}
for name, f in [("skills_base", "d_skills_4_base.jsonl"), ("skills_h_base", "d_skills_4_h_base.jsonl"), ("skills_h_pool256_k4_q25", "d_skills_4_h_pool256_k4_q25.jsonl")]:
    rs = [r for r in rows(f) if 650 <= r["seed"] < 660]; arms[name] = dict(ratio=[r["ratio"] for r in rs], all_right=[float(r["ok"]) for r in rs], sep_ok=[float(r["sep_ok"]) for r in rs])
lr = rows("ladder_main.jsonl")
for k in ("base", "all", "pool256", "pool256_k"):
    arms["ladder_" + k] = dict(ratio=[r[k]["work"] / r["sep"] for r in lr], all_right=[float(r[k]["ok"]) for r in lr])
for k, v in arms.items(): print(k, "median ratio %.2f (range %.2f-%.2f), all right %d/%d" % (np.median(v["ratio"]), min(v["ratio"]), max(v["ratio"]), sum(v["all_right"]), len(v["ratio"])))
if len(sys.argv) > 1:
    e = protocol.report("sc006-does-it-carry-over", {"arms": arms}, notes=sys.argv[1], agent="scaling"); print(e["verdict"], json.dumps(e["judge"])[:500])
