"""Tables for the rule runs. Usage: rep002.py <tag> [--arms a b c] [--write <experiment id> <arm,...>]"""
import sys, os, json, statistics as st, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../swarm")))
TASKS = ["sumdiff", "compare", "calc", "B1", "B2", "pointer", "largest4", "shapecolour", "count8"]
KINDS = ["add", "prod", "gate", "mask", "group", "max", "eq", "div", "run"]
tag = sys.argv[1]
rows = [json.loads(l) for l in open(os.path.join(HERE, "results", f"rows_{tag}.jsonl"))]
arms_wanted = sys.argv[sys.argv.index("--arms") + 1:] if "--arms" in sys.argv else sorted({r["arm"] for r in rows})
arms_wanted = [a for a in arms_wanted if not a.startswith("--")]

def cell(rs):
    ok = [r for r in rs if r["fit"]]
    return dict(n=len(rs), fit=len(ok), conns=st.median(r["conns"] for r in rs), hidden=st.median(r["hidden"] for r in rs),
                held=(st.fmean(r["held"] for r in ok) if ok else None), heldall=st.fmean(r["held"] if r["fit"] else 0 for r in rs),
                nk=st.fmean(r["nkinds"] for r in rs), work=st.median(r["work"] for r in rs))

def kindcount(rs):
    c = collections.Counter()
    for r in rs:
        for k in r["kinds"]: c[k] += 1
    return ", ".join(f"{k}:{v}" for k, v in c.most_common())

if __name__ == "__main__":
    print("| task | arm | learned | kinds in final networks (runs containing it) | hidden (median) | connections per answer (median) | held-back share right (learned runs) | distinct kinds per network (mean) | billed work (median) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for t in TASKS:
        for a in arms_wanted:
            rs = [r for r in rows if r["task"] == t and r["arm"] == a]
            if not rs: continue
            c = cell(rs)
            print(f"| {t} | {a} | {c['fit']}/{c['n']} | {kindcount(rs)} | {c['hidden']:.0f} | {c['conns']:.0f} | {('%.2f' % c['held']) if c['held'] is not None else '-'} | {c['nk']:.2f} | {c['work']:.1e} |")
    print()
    for a in arms_wanted:
        rs = [r for r in rows if r["arm"] == a]
        if rs:
            c = cell(rs); print("POOLED", a, "runs", c["n"], "learned", c["fit"], "median conns", c["conns"], "mean distinct kinds", round(c["nk"], 2), "mean held(all runs)", round(c["heldall"], 3))
    if "--write" in sys.argv:
        import protocol
        i = sys.argv.index("--write"); eid = sys.argv[i + 1]; want = sys.argv[i + 2].split(",")
        arms = {}
        for a in want:
            for scope in ["all"] + TASKS:
                rs = [r for r in rows if r["arm"] == a and (scope == "all" or r["task"] == scope)]
                if not rs: continue
                d = dict(nkinds=[r["nkinds"] for r in rs], fit=[r["fit"] for r in rs], conns=[r["conns"] for r in rs], hidden=[r["hidden"] for r in rs],
                         held_f=[r["held"] if r["fit"] else 0.0 for r in rs], work=[r["work"] for r in rs])
                for k in KINDS: d["has_" + k] = [int(k in r["kinds"]) for r in rs]
                arms[f"{scope}:{a}"] = d
        out = protocol.report(eid, {"arms": arms}, notes=f"Rows in growing_networks/work/kinds/results/rows_{tag}.jsonl")
        print(out["verdict"]); print(json.dumps(out["judge"], indent=0)[:3500])
