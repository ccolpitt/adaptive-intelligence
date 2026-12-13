"""report1.py [cp001|cp002|table]: write the registered results of cp001 / cp002 once, or just print the table."""
import sys, json, statistics
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
import numpy as np
C = "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/copyadapt/cache/"
R = lambda fam, n=4, tag="main": json.load(open(C + f"rows_{tag}_{fam}_{n}.json"))
med = lambda v: float(np.median(v))
NAMES = {"open": "shared", "frozen": "frozen", "copy_all": "copy_all", "copy_allhidden": "copy_allhidden", "copy_lastnet": "copy_lastnet", "copy_allmerge": "copy_allmerge", "separate": "fresh_w", "s1": "s1"}


def measures(rows, arm):
    out = dict(b3_steps=[], b4_steps=[], b2_steps=[], ratio_sep=[], ratio_s1=[], all_right=[], memory_ratio=[], memory_ratio_s1=[], compute=[])
    for sd in sorted(rows):
        r = rows[sd]
        if arm not in r or "fresh_w" not in r: continue
        x = r[arm]; st = x.get("stages") or []
        if st:
            byname = {q["task"]: q for q in st}
            for k, nm in (("b2_steps", "B2"), ("b3_steps", "B3"), ("b4_steps", "B4")):
                out[k].append(byname[nm]["steps"] if nm in byname else None)
        out["ratio_sep"].append(x["compute"] / r["fresh_w"]["compute"]); out["compute"].append(x["compute"])
        if "s1" in r: out["ratio_s1"].append(x["compute"] / r["s1"]["compute"]); out["memory_ratio_s1"].append(x["memory"] / r["s1"]["memory"])
        out["all_right"].append(1.0 if x["all_ok"] else 0.0); out["memory_ratio"].append(x["memory"] / r["fresh_w"]["memory"])
    return {k: v for k, v in out.items() if v}


def table(rows, arms):
    print(f"{'arm':16} {'right':>6} {'B2 steps':>9} {'B3 steps':>9} {'B4 steps':>9} {'compute':>10} {'x separate':>11} {'x S1':>6} {'memory':>8} {'mem x sep':>10}")
    for a in arms:
        m = measures(rows, NAMES.get(a, a))
        if not m: continue
        f = lambda k: f"{med([v for v in m[k] if v is not None]):9.0f}" if k in m else f"{'-':>9}"
        print(f"{a:16} {int(sum(m['all_right'])):>3}/{len(m['all_right']):<2} {f('b2_steps')} {f('b3_steps')} {f('b4_steps')} {med(m['compute']):10.2e} {med(m['ratio_sep']):11.2f} {med(m['ratio_s1']) if 'ratio_s1' in m else float('nan'):6.2f} {med([rows[s][NAMES.get(a, a)]['memory'] for s in rows if NAMES.get(a, a) in rows[s]]):8.0f} {med(m['memory_ratio']):10.2f}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "table"
    rows = R("nested"); ARMS = ["separate", "s1", "open", "frozen", "copy_all", "copy_allhidden", "copy_lastnet", "copy_allmerge"]
    if which == "table": table(rows, ARMS)
    if which == "cp001":
        res = {"arms": {a: measures(rows, NAMES[a]) for a in ARMS if a not in ("s1",)}}
        res["arms"]["separate"] = measures(rows, "fresh_w")
        notes = ("Seeds 300-309, B1..B4. separate = fresh_w (every trick). Copy settings from tuning seeds 100-102. All ratios paired by seed. "
                 "Extra arms (copy_allhidden, copy_lastnet, copy_allmerge) are reported but not part of the prediction. copy_allhidden and copy_lastnet are identical on B1..B4. Details: swarm/agents/copyadapt/handoff.md.")
        e = protocol.report("cp001-brackets-four-arms", res, notes=notes, agent="copyadapt"); print(e["verdict"], e["judge"])
    if which == "cp002":
        real = measures(rows, "copy_all"); a = measures(R("shuf"), "copy_all"); b = measures(R("shufv"), "copy_all")
        fr = {"fresh_real": measures(rows, "fresh_w")}
        res = {"arms": {"copy_all_real": {"b3_steps": [v for v, sd in zip(real["b3_steps"], sorted(rows))]}, "copy_all_shuffled_rows": {"b3_steps": a["b3_steps"]}, "copy_all_shuffled_values": {"b3_steps": b["b3_steps"]}}}
        notes = "Seeds 300-309. b3_steps = steps of the B3 stage (after B1, B2 real or shuffled). Fresh separate B3 median steps for reference are in the handoff."
        e = protocol.report("cp002-reuse-or-warm-start", res, notes=notes, agent="copyadapt"); print(e["verdict"], e["judge"])
