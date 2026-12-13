import sys, json, numpy as np
rows = json.load(open(sys.argv[1])); arms = sys.argv[2].split(";"); base = sys.argv[3] if len(sys.argv) > 3 else "sep_g"
sd = sorted(rows)
for a in arms:
    r = [rows[s][a]["compute"] / rows[s][base]["compute"] for s in sd if a in rows[s]]
    ok = sum(rows[s][a]["all_ok"] for s in sd if a in rows[s])
    b3 = [x["steps"] for s in sd if a in rows[s] for x in rows[s][a]["stages"] if x["task"] == "B3"]
    print("%-45s x%s med %.2f (%.2f-%.2f) below1 %d/%d right %d  B3 steps %s" % (a, base, np.median(r), min(r), max(r), sum(x < 1 for x in r), len(r), ok, b3))
