import json, statistics as st, sys
H = "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/deepladder/"
rows = [json.loads(l) for f in ("final_A.jsonl", "final_B.jsonl") for l in open(H + f)]
for sep in ("sep_add", "sep_any"):
    bill = {}
    for r in rows:
        if r["arm"] == sep: bill[r["seed"]] = bill.get(r["seed"], 0) + r["work"]
    for a in ("shared_wide", "shared_l1", "shared_l2_00", "shared_l2_01"):
        R = [r["work"] / bill[r["seed"]] for r in rows if r["arm"] == a]
        print(sep, a, "n=%d median %.2f min %.2f max %.2f below1 %d" % (len(R), st.median(R), min(R), max(R), sum(x < 1 for x in R)))
