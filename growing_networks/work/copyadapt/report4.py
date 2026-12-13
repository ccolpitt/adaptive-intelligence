"""report4.py [table|cp005]: unrelated tasks (ops 4/8/16), seeds 300-304."""
import sys, json
from report1 import *
ARMS = ["fresh_w", "copy_frozenrel", "copy_related", "copy_relsub", "copy_related_fc", "copy_lastlayer", "copy_allhidden"]
NAMES.update({x: x for x in ARMS})
NS = (4, 8, 16)


def srat(rows, arm):
    out = []
    for sd in sorted(rows):
        r = rows[sd]
        if arm not in r or "fresh_w" not in r: continue
        f = {s["task"]: s["steps"] for s in r["fresh_w"]["stages"]}; c = {s["task"]: s["steps"] for s in r[arm]["stages"]}
        names = [s["task"] for s in r["fresh_w"]["stages"]][1:]
        q = [c[n] / f[n] for n in names if n in c and f[n]]
        if q: out.append(float(np.median(q)))
    return out


def comb(m, k): return 0.6 * med(m["ratio_sep"]) + 0.4 * med(m["memory_ratio"])


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "table"
    res = {"arms": {}}
    for n in NS:
        rows = R("ops", n, "unrel")
        print("tasks", n); table(rows, ARMS)
        for a in ARMS:
            m = measures(rows, a)
            if not m or a == "fresh_w": continue
            m["stage_steps_ratio"] = srat(rows, a); res["arms"][f"{a}_n{n}"] = m
            print(f"   {a:16} later-stage steps ratio vs fresh {med(m['stage_steps_ratio']):.2f}   combined (0.6 compute + 0.4 memory, vs separate) {comb(m, n):.2f}")
    if which == "cp005":
        notes = "Seeds 300-304 at 4, 8, 16 tasks (c_ops family, easy-to-hard order). Compute and memory ratios against fresh_w on the same seed. copy_allhidden only at 4 and 8. stage_steps_ratio = median over later tasks of steps(copy)/steps(fresh_w) on the same task."
        e = protocol.report("cp005-unrelated-copy", res, notes=notes, agent="copyadapt"); print(e["verdict"], [(p["verdict"], p.get("left"), p.get("right")) for p in e["judge"]["parts"]])
