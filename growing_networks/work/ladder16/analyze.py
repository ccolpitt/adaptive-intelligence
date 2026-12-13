import json, os, statistics as st, sys
import l16, pick
H = os.path.dirname(os.path.abspath(__file__))
SEEDS = list(range(8000, 8010))
rows = [json.loads(l) for l in open(os.path.join(H, "final_rows.jsonl"))]
sep = {}
shared = {}
for r in rows:
    if r["arm"].startswith("sep_"):
        sep.setdefault(r["arm"], {}).setdefault(r["seed"], {})[r["task"]] = r
    else:
        shared.setdefault(r["arm"], {})[r["seed"]] = r
def bill(arm, s):
    return sum(r["work"] for r in sep[arm][s].values())
def sep_ok(arm, s):
    return all(r["ok"] for r in sep[arm][s].values())
def summary():
    out = {}
    for a in sep:
        w = [bill(a, s) for s in SEEDS if s in sep[a] and len(sep[a][s]) == 16]
        out[a] = dict(median=st.median(w), allok=sum(sep_ok(a, s) for s in SEEDS if s in sep[a]), n=len(w))
        print(a, "bill median %.3g range %.3g..%.3g all learned %d of %d" % (out[a]["median"], min(w), max(w), out[a]["allok"], len(w)))
    base = "sep_tuned"
    res = {}
    for a, d in shared.items():
        ss = [s for s in SEEDS if s in d]
        ratio = [d[s]["work"] / bill(base, s) for s in ss]
        res[a] = dict(ratio=ratio, below1=[float(x < 1) for x in ratio], all_right=[float(d[s]["ok"]) for s in ss],
                      work=[d[s]["work"] for s in ss], peak=[d[s]["peak"] for s in ss], mem=[d[s]["mem"] for s in ss], cfg=d[ss[0]].get("cfg"))
        print("%-14s ratio median %.2f range %.2f..%.2f below1 %d/%d all right %d/%d work median %.3g cfg %s" % (
            a, st.median(ratio), min(ratio), max(ratio), sum(x < 1 for x in ratio), len(ss), sum(d[s]["ok"] for s in ss), len(ss), st.median(res[a]["work"]), res[a]["cfg"]))
    return out, res
def per_task(arm="shared"):
    d = shared[arm]
    print("task | alone: cfg, steps, work | in sequence: steps, work | running alone | running sequence")
    ra = rs = 0; first = None
    for t in l16.ORDER:
        sa = st.median(sep["sep_tuned"][s][t]["steps"] for s in SEEDS); wa = st.median(sep["sep_tuned"][s][t]["work"] for s in SEEDS)
        ss = st.median([x["steps"] for s in SEEDS for x in d[s]["stages"] if x["task"] == t])
        ws = st.median([x["work"] for s in SEEDS for x in d[s]["stages"] if x["task"] == t])
        ra += wa; rs += ws
        if first is None and rs < ra: first = t
        print("%s | %d, %.2e | %d, %.2e | %.2e | %.2e" % (t, sa, wa, ss, ws, ra, rs))
    print("running total first below alone after:", first)
    # lessons share in B stages
    tot = {k: sum(x[k] for s in SEEDS for x in d[s]["stages"]) for k in ("new", "old", "test")}
    print("shared compute split new/old lessons/tests:", {k: round(v / sum(tot.values()), 3) for k, v in tot.items()})
if __name__ == "__main__":
    summary()
    if "shared" in shared: per_task("shared")
