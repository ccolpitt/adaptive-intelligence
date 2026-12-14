"""Bundles: python rep005.py <tag> <bundle arm> <experiment id> [--write]. Control = set_prod_group_max rows of k004 on seeds 9100-9104."""
import sys, os, json, statistics as st, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../swarm")))
TASKS = ["sumdiff", "compare", "calc", "B1", "B2", "pointer", "largest4", "shapecolour", "count8"]
tag, arm, eid = sys.argv[1:4]
ld = lambda t: [json.loads(l) for l in open(os.path.join(HERE, "results", f"rows_{t}.jsonl"))]
ctl = [r for r in ld("k004") if r["arm"] == "set_prod_group_max" and r["seed"] <= 9104]
bun = [r for r in ld(tag) if r["arm"] == arm]
rows = ctl + bun
def line(rs): return (f"{sum(r['fit'] for r in rs)}/{len(rs)} learned, {st.median(r['conns'] for r in rs):.0f} conns, work {st.median(r['work'] for r in rs):.1e}, held {st.fmean(r['held'] if r['fit'] else 0 for r in rs):.2f}")
print("| task | menu without bundles | menu with bundles | bundles chosen (runs) |"); print("|---|---|---|---|")
for t in TASKS + ["all"]:
    a = [r for r in ctl if t == "all" or r["task"] == t]; b = [r for r in bun if t == "all" or r["task"] == t]
    ch = collections.Counter(c for r in b for c in r["chosen"] if ">" in c)
    print(f"| {t} | {line(a)} | {line(b)} | {dict(ch)} |")
sc = collections.defaultdict(set); n = collections.Counter()
for r in bun:
    for c in r["chosen"]:
        if ">" in c: sc[c].add(r["task"]); n[c] += 1
print("bundle scores (different tasks, runs):", {k: (len(v), n[k]) for k, v in sc.items()})
if "--write" in sys.argv:
    import protocol
    out = {}
    for name, rs0 in (("set_prod_group_max", ctl), (arm, bun)):
        for scope in ["all"] + TASKS:
            rs = [r for r in rs0 if scope == "all" or r["task"] == scope]
            out[f"{scope}:{name}"] = dict(fit=[r["fit"] for r in rs], conns=[r["conns"] for r in rs], work=[r["work"] for r in rs], held_f=[r["held"] if r["fit"] else 0.0 for r in rs])
    o = protocol.report(eid, {"arms": out}, notes=f"Rows in results/rows_{tag}.jsonl; control from rows_k004.jsonl seeds 9100-9104")
    print(o["verdict"])
    for p in o["judge"]["parts"]: print(p)
