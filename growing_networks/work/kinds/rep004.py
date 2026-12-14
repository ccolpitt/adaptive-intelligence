"""kinds004: best size per task over all arms (seeds 9100-9105), and which arms are within a quarter (1.25x) of the best on every task."""
import sys, os, json, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../swarm")))
TASKS = ["sumdiff", "compare", "calc", "B1", "B2", "pointer", "largest4", "shapecolour", "count8"]
SEEDS = [9100, 9101, 9102, 9103, 9104, 9105]
ld = lambda tag: [json.loads(l) for l in open(os.path.join(HERE, "results", f"rows_{tag}.jsonl"))]
rows = [r for r in ld("k002") + ld("k004") if r["seed"] in SEEDS] + [r for r in ld("k003") if r["seed"] in SEEDS] + [r for r in ld("k005") if r["seed"] in SEEDS]
arms = sorted({r["arm"] for r in rows})
def med(a, t, key="conns"):
    rs = [r for r in rows if r["arm"] == a and r["task"] == t]
    return (st.median(r[key] for r in rs), sum(r["fit"] for r in rs), len(rs), st.fmean(r["held"] if r["fit"] else 0 for r in rs)) if rs else None
best = {t: min(med(a, t)[0] for a in arms if med(a, t) and med(a, t)[1] >= 0.8 * med(a, t)[2]) for t in TASKS}
bestheld = {}
print("best median connections per answer over all arms (arms that learned at least 80% of runs):", best)
print("| arm | " + " | ".join(TASKS) + " | tasks within 1.25 x best and learned on at least 5 of 6 | all runs learned | pooled median conns |"); print("|---|" + "---|" * (len(TASKS) + 3))
for a in arms:
    line, ok = [], 0
    for t in TASKS:
        m = med(a, t)
        if not m or m[2] < 4: line.append("-"); continue
        good = m[0] <= 1.25 * best[t] and m[1] >= 0.8 * m[2]; ok += good
        line.append(f"{m[0]:.0f} ({m[0] / best[t]:.2f}x){'' if good else ' X'}")
    rs = [r for r in rows if r["arm"] == a]
    print(f"| {a} | " + " | ".join(line) + f" | {ok}/9 | {sum(r['fit'] for r in rs)}/{len(rs)} | {st.median(r['conns'] for r in rs):.0f} |")
if "--write" in sys.argv:
    import protocol
    out = {}
    for a in ["addonly", "k05", "set_prod_group_max", "set_prod_group", "set_prod_group_max_run", "set_prod_group_max_mask"]:
        for scope in ["all"] + TASKS:
            rs = [r for r in rows if r["arm"] == a and (scope == "all" or r["task"] == scope)]
            if rs: out[f"{scope}:{a}"] = dict(fit=[r["fit"] for r in rs], conns=[r["conns"] for r in rs], held_f=[r["held"] if r["fit"] else 0.0 for r in rs], nkinds=[r["nkinds"] for r in rs], work=[r["work"] for r in rs])
    o = protocol.report("kinds004-smallest-set", {"arms": out}, notes="Seeds 9100-9105; addonly and k05 rows from rows_k002.jsonl, set arms from rows_k004.jsonl")
    print(o["verdict"])
    for p in o["judge"]["parts"]: print(p)
