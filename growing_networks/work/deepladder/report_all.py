"""Reads final_A.jsonl (and final_B.jsonl if present): prints ratio tables and, with --register, reports dl-001..dl-003 to the protocol.
Usage: report_all.py [--register] [rowsfile]    (the default rowsfile is final_A.jsonl; running without --register never writes a record)"""
import json, os, sys, statistics as st
H = os.path.dirname(os.path.abspath(__file__))
args = [a for a in sys.argv[1:] if not a.startswith("--")]
fn = os.path.join(H, args[0] if args else "final_A.jsonl")
rows = [json.loads(l) for l in open(fn)]
arms = sorted({r["arm"] for r in rows})
bill, learned = {}, {}
for a in arms:
    if a.startswith("sep"):
        for r in rows:
            if r["arm"] == a:
                bill.setdefault(a, {}); learned.setdefault(a, {})
                bill[a][r["seed"]] = bill[a].get(r["seed"], 0) + r["work"]; learned[a][r["seed"]] = learned[a].get(r["seed"], True) and r["ok"]
seeds = sorted(set.intersection(*[set(v) for v in bill.values()]))
shared = {a: {r["seed"]: r for r in rows if r["arm"] == a} for a in arms if a.startswith("shared")}


def ratios(a, sep):
    return [shared[a][s]["work"] / bill[sep][s] for s in seeds if s in shared[a]]


for sep in bill:
    print(sep, "median bill %.3g, all 16 learned on %d of %d seeds" % (st.median(bill[sep][s] for s in seeds), sum(learned[sep][s] for s in seeds), len(seeds)))
print("bill ratio sep_any / sep_add: median %.2f" % st.median(bill["sep_any"][s] / bill["sep_add"][s] for s in seeds) if "sep_any" in bill else "")
for a in shared:
    for sep in bill:
        R = ratios(a, sep)
        if R:
            print("%-14s vs %-8s shared median %.3g | ratio median %.2f (%.2f to %.2f) | below 1 on %d of %d | all right %d of %d" % (
                a, sep, st.median(shared[a][s]["work"] for s in seeds if s in shared[a]), st.median(R), min(R), max(R), sum(x < 1 for x in R), len(R),
                sum(shared[a][s]["ok"] for s in seeds if s in shared[a]), len(R)))
if "--register" in sys.argv:
    sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
    import protocol
    pa = os.environ.get("PROD_ARM", "shared_asym")
    def arm(a, sep):
        return {"ratio": ratios(a, sep), "below_1": [float(x < 1) for x in ratios(a, sep)], "all_right": [float(shared[a][s]["ok"]) for s in seeds],
                "work": [shared[a][s]["work"] for s in seeds]}
    sepd = lambda a: {"work": [bill[a][s] for s in seeds], "all_right": [float(learned[a][s]) for s in seeds]}
    notes = {"dl-001-separate-bill-products": "separate bills on seeds %s" % seeds,
             "dl-002-ladder-with-products": "shared_prod arm is %s (best tuned product variant by tuning-seed median compute)." % pa,
             "dl-003-tuned-adding-only-ladder": "shared_wide = one layer, tuned size/rate/test interval/lesson count."}
    res = {"dl-001-separate-bill-products": {"arms": {"sep_add": sepd("sep_add"), "sep_any": sepd("sep_any")}},
           "dl-002-ladder-with-products": {"arms": {"sep_any": sepd("sep_any"), "shared_prod": arm(pa, "sep_any")}},
           "dl-003-tuned-adding-only-ladder": {"arms": {"sep_add": sepd("sep_add"), "shared_wide": arm("shared_wide", "sep_add")}}}
    for i, r in res.items():
        e = protocol.report(i, r, notes=notes[i] + " Rows: growing_networks/work/deepladder/final_A.jsonl.", agent="deepladder")
        print(i, e["verdict"])
