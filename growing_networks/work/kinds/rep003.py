"""kinds003: leave-one-kind-out. Matched seeds 9100-9103. Usage: rep003.py [--write]"""
import sys, os, json, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../swarm")))
TASKS = ["sumdiff", "compare", "calc", "B1", "B2", "pointer", "largest4", "shapecolour", "count8"]
SEEDS = [9100, 9101, 9102, 9103]
ld = lambda tag: [json.loads(l) for l in open(os.path.join(HERE, "results", f"rows_{tag}.jsonl"))]
base = [r for r in ld("k002") if r["arm"] == "k05" and r["seed"] in SEEDS]
add = [r for r in ld("k002") if r["arm"] == "addonly" and r["seed"] in SEEDS]
rows = base + ld("k003") + add
arms = ["k05"] + sorted({r["arm"] for r in rows if r["arm"].startswith("minus_")}) + ["addonly"]
KINDS = ["add", "prod", "gate", "mask", "group", "max", "eq", "div", "run"]
def get(a, t): return [r for r in rows if r["arm"] == a and (t == "all" or r["task"] == t)]
print("| task | " + " | ".join(arms) + " |"); print("|---|" + "---|" * len(arms))
for t in TASKS + ["all"]:
    line = []
    for a in arms:
        rs = get(a, t)
        if not rs: line.append("-"); continue
        ok = [r for r in rs if r["fit"]]
        line.append(f"{len(ok)}/{len(rs)} learned, {st.median(r['conns'] for r in rs):.0f} conns, held {st.fmean(r['held'] if r['fit'] else 0 for r in rs):.2f}")
    print(f"| {t} | " + " | ".join(line) + " |")
if "--write" in sys.argv:
    import protocol
    out = {}
    for a in arms:
        for scope in ["all"] + TASKS:
            rs = get(a, scope)
            if rs: out[f"{scope}:{a}"] = dict(fit=[r["fit"] for r in rs], conns=[r["conns"] for r in rs], held_f=[r["held"] if r["fit"] else 0.0 for r in rs], nkinds=[r["nkinds"] for r in rs])
    o = protocol.report("kinds003-leave-one-kind-out", {"arms": out}, notes="k05 rows restricted to seeds 9100-9103 for matching; rows in results/rows_k002.jsonl and rows_k003.jsonl")
    print(o["verdict"])
    for p in o["judge"]["parts"]: print(p)
