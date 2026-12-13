import json, sys, statistics as st, collections, os
HERE = os.path.dirname(os.path.abspath(__file__))
tag = sys.argv[1] if len(sys.argv) > 1 else "main"
rows = [json.loads(l) for l in open(os.path.join(HERE, "results", f"rows_{tag}.jsonl"))]
R = {(r["task"], r["seed"], r["arm"]): r for r in rows}
SEEDS = sorted({r["seed"] for r in rows})
hf = lambda r: r["held"] if r["fit"] else 0.0
def cmp(a, b, tasks=("sumdiff", "compare", "calc", "pointer", "shapecolour")):
    out = []
    for t in tasks:
        d = [hf(R[(t, s, a)]) - hf(R[(t, s, b)]) for s in SEEDS if (t, s, a) in R and (t, s, b) in R]
        if not d: continue
        w = sum(x > 0.02 for x in d); l = sum(x < -0.02 for x in d)
        out.append(f"{t}: mean {st.fmean(d):+.2f}, better {w}, tied {len(d)-w-l}, worse {l}")
    return out
for a, b in [("full_slice", "full_work_q"), ("full_slice_10", "full_work_10"), ("full_slice_05", "full_work_05"), ("full_work_q", "full_work"), ("full_work", "person"), ("full_slice", "person_q"), ("full_work_q", "person_q"), ("full_work", "addonly")]:
    print(f"{a} minus {b} (held-back accuracy, paired by seed)"); [print("   ", l) for l in cmp(a, b)]
# right-part share
RIGHT = {"sumdiff": "a", "compare": "a", "calc": "p", "pointer": "G", "shapecolour": "g"}
print("share of runs whose final network contains the person's part (compare: adding or gate; sums: adding or gate):")
for arm in ("full_work", "full_work_q", "full_slice", "full_slice_10", "full_slice_05"):
    s = []
    for t in RIGHT:
        n = 0
        for sd in SEEDS:
            p = R[(t, sd, arm)]["parts"]
            ok = (RIGHT[t] in p) or (t in ("sumdiff", "compare") and "g" in p)
            n += ok
        s.append(f"{t} {n}/10")
    print("  ", arm, ", ".join(s))
