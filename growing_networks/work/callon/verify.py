"""verify.py S.jsonl ZS.jsonl : per link median ratios B/A, C/A, Z/A on new starts, and the verdict line.  20261216"""
import sys, json, collections, numpy as np
d = collections.defaultdict(lambda: collections.defaultdict(dict))
for fn in sys.argv[1:3]:
    for l in open(fn):
        r = json.loads(l); d[(r["parent"], r["child"])][r["arm"]][r["seed"]] = r
bad = 0; n = 0
for k, a in sorted(d.items(), key=lambda kv: kv[0][1]):
    if "Z" not in a or "A" not in a: continue
    m = lambda x: float(np.median([v["E"] for v in a[x].values()]))
    if np.median([v["steps"] for v in a["A"].values()]) < 10: continue
    b, c, z = m("B") / m("A"), m("C") / m("A"), m("Z") / m("A"); n += 1; bad += not (b < c - 0.1 and b < z - 0.1)
    print("%s -> %s  B/A %.2f  C/A %.2f  Z/A %.2f  %s" % (k[0], k[1], b, c, z, "parent beats both" if (b < c - 0.1 and b < z - 0.1) else "NOT clearly"))
print("links where the parent does NOT clearly beat both controls: %d of %d" % (bad, n))
