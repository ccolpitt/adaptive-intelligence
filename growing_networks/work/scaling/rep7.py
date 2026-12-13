import sys, json, numpy as np
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol, bill1
bill1.SEEDS[:] = [660, 670]
c = json.load(open(bill1.R.parent / "sepcache.json")); arms = {}
for n in (4, 8, 16):
    for a in ("base", "h_pool256_k4_q25", "g8_pool256_k4_q25", "g8_h_base"):
        rs = bill1.rows(n, a)
        sr = [[s["compute"] / c[f"c_ops|{n}|{r['seed']}"]["per"][k] for k, s in enumerate(r["stages"])] for r in rs]
        d = dict(ratio=[r["ratio"] for r in rs], all_right=[float(r["ok"]) for r in rs], compute=[r["compute"] for r in rs], slips=[r["slips"] for r in rs])
        if n == 16 and all(len(x) == 16 for x in sr):
            e = [np.median(x[:8]) for x in sr]; l = [np.median(x[8:]) for x in sr]; d["late_over_early"] = [b / a_ for a_, b in zip(e, l)]; d["early"] = e; d["late"] = l
        arms[f"{a}_{n}"] = d
for k, v in arms.items(): print(k, "ratio median %.1f (%.1f-%.1f) all right %d/%d" % (np.median(v["ratio"]), min(v["ratio"]), max(v["ratio"]), sum(v["all_right"]), len(v["ratio"])), ("stage ratio early %.1f late %.1f" % (np.median(v["early"]), np.median(v["late"]))) if "early" in v else "")
if len(sys.argv) > 2:
    e = protocol.report(sys.argv[1], {"arms": arms}, notes=sys.argv[2], agent="scaling"); print(e["verdict"], json.dumps(e["judge"])[:600])
