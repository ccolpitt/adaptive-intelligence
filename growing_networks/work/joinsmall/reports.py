"""reports.py jsNNN | table   -- builds the results of one registered experiment from the rows files, writes it once, prints tables."""
import sys, json, os
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); med = lambda v: float(np.median(v))
NOTES = ("Test seeds 1100-1109 (never used for tuning, which used 1000-1007). Ratios are paired by seed: arm compute divided by sepfinal compute (separate networks with the same code and settings). "
         "Predictions were written after tuning had shown the direction of the main effects. Details: swarm/agents/joinsmall/handoff.md.")


def load(f): return json.load(open(f"{H}/{f}"))


def b3(r):
    for s in r["stages"]:
        if s["task"] == "B3": return s["steps"]


def measures(rows, arm, base="sepfinal", ref=None, ntasks=None):
    m = dict(ratio_sep=[], ratio_fresh=[], ratio_sepg=[], ratio_jfinal=[], below_one=[], b3_steps=[], all_right=[], n_joined=[], compute=[])
    for sd in sorted(rows, key=int):
        r = rows[sd]; a = r[arm]
        m["ratio_sep"].append(a["compute"] / r[base]["compute"]); m["ratio_fresh"].append(a["compute"] / r["fresh_w"]["compute"])
        if "sep_g" in r: m["ratio_sepg"].append(a["compute"] / r["sep_g"]["compute"])
        if "jfinal" in r: m["ratio_jfinal"].append(a["compute"] / r["jfinal"]["compute"])
        m["below_one"].append(1.0 if a["compute"] < r[base]["compute"] else 0.0); m["b3_steps"].append(b3(a)); m["all_right"].append(1.0 if a["all_ok"] else 0.0)
        m["n_joined"].append(len(a["stages"]) - len(a["groups"]) if "groups" in a else 0); m["compute"].append(a["compute"])
    return {k: v for k, v in m.items() if v and any(x is not None for x in v)}


def line(rows, arm, base="sepfinal"):
    m = measures(rows, arm, base); rr = m["ratio_sep"] if base == "sepfinal" else [rows[s][arm]["compute"] / rows[s][base]["compute"] for s in rows]
    return f"{arm:12} median x {base} {med(rr):5.2f} (range {min(rr):.2f}-{max(rr):.2f}) below 1 on {sum(x < 1 for x in rr)}/{len(rr)}; right {int(sum(m['all_right']))}/{len(rr)}; B3 steps {med([x for x in m['b3_steps'] if x is not None]) if m.get('b3_steps') else '-'}; joined {med(m['n_joined']):.0f}"


def three(rows, a="jfinal", b="sepfinal"):
    L = [rows[s][a]["compute"] / rows[s][b]["compute"] for s in rows]
    Aq = [sum(rows[s][a]["perq"].values()) / sum(rows[s][b]["perq"].values()) for s in rows]
    Aall = [sum(rows[s][a]["perq_all"].values()) / sum(rows[s][b]["perq_all"].values()) for s in rows]
    M = [rows[s][a]["memory"] / rows[s][b]["memory"] for s in rows]
    be = []
    for s in rows:
        dl = rows[s][b]["compute"] - rows[s][a]["compute"]; dq = (sum(rows[s][b]["perq"].values()) - sum(rows[s][a]["perq"].values()))
        be.append(None)
    return dict(learning=med(L), answering_part_only=med(Aq), answering_whole_group=med(Aall), memory=med(M),
                answering_range_whole=(min(Aall), max(Aall)))


if __name__ == "__main__":
    which = sys.argv[1]
    nested = load("rows_final_nested.json"); lad = load("rows_final_ladder.json")
    if which == "table":
        for nm, rows in (("nested", nested), ("ladder", lad)):
            print(nm)
            for a in rows[sorted(rows)[0]]: print("  ", line(rows, a))
            for a in ("fresh_w", "sep_g"): print("   jfinal / %s: median %.2f" % (a, med([rows[s]["jfinal"]["compute"] / rows[s][a]["compute"] for s in rows])))
            print("   three ratios jfinal/sepfinal", three(rows))
        for n in (4, 8, 16):
            rows = load(f"rows_final_ops{n}.json"); print("ops", n); [print("  ", line(rows, a)) for a in ("fresh_w", "sepfinal", "jfinal")]
            print("   jfinal / fresh_w: median %.2f" % med([rows[s]["jfinal"]["compute"] / rows[s]["fresh_w"]["compute"] for s in rows]), three(rows))
        sys.exit()
    import protocol
    if which == "js001": arms = ["fresh_w", "sep_g", "grp", "sepfinal", "jfinal"]; rows = nested
    if which == "js002": arms = ["jfinal", "jpart_fit", "jpart_corr", "jpart_probe"]; rows = nested
    if which == "js003": arms = ["jfinal", "j_lr05", "j_lock", "j_les1", "j_head20"]; rows = nested
    if which == "js004": arms = ["fresh_w", "sep_g", "sepfinal", "jfinal"]; rows = lad
    if which in ("js001", "js002", "js003", "js004"):
        res = {"arms": {a: measures(rows, a) for a in arms}}
        for a in arms: print(line(rows, a))
        e = protocol.report({"js001": "js001-join-without-warm-up", "js002": "js002-join-on-a-part", "js003": "js003-practice-on-old-tasks", "js004": "js004-whole-ladder"}[which], res, notes=NOTES, agent="joinsmall")
        print(e["verdict"], json.dumps(e["judge"])[:1500])
    if which == "js005":
        res = {"arms": {}}
        for n in (4, 8, 16):
            rows = load(f"rows_final_ops{n}.json"); res["arms"][f"jfinal{n}"] = measures(rows, "jfinal"); print(n, line(rows, "jfinal"))
        res["arms"]["sepfinal"] = measures(load("rows_final_ops8.json"), "sepfinal")
        e = protocol.report("js005-unrelated-operations", res, notes=NOTES, agent="joinsmall"); print(e["verdict"], json.dumps(e["judge"])[:1500])
