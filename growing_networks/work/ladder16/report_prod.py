import json, os, statistics as st, sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
import analyze as A
H = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(l) for l in open(os.path.join(H, "final_prod_rows.jsonl"))]
sepp = {}; shp = {}
for r in rows:
    if r["arm"] == "sep_prod50": sepp.setdefault(r["seed"], {})[r["task"]] = r
    elif r["arm"] == "prod50": shp[r["seed"]] = r
S = A.SEEDS
bill = [sum(sepp[s][t]["work"] for t in A.l16.ORDER) for s in S]
sepok = [all(sepp[s][t]["ok"] for t in A.l16.ORDER) for s in S]
ratio = [shp[s]["work"] / b for s, b in zip(S, bill)]
base = [A.shared["shared"][s]["work"] / A.bill("sep_tuned", s) for s in S]
print("prod50 separate bill median %.3g (all learned %d/10); shared median %.3g (all right %d/10, cfg %s); ratio median %.2f range %.2f..%.2f below1 %d/10; tanh ratio median %.2f" % (
    st.median(bill), sum(sepok), st.median(shp[s]["work"] for s in S), sum(shp[s]["ok"] for s in S), shp[S[0]]["cfg"], st.median(ratio), min(ratio), max(ratio), sum(x < 1 for x in ratio), st.median(base)))
res = {"arms": {"prod50": {"ratio_gap": [abs(a - b) for a, b in zip(ratio, base)], "ratio": ratio, "all_right": [float(shp[s]["ok"]) for s in S]},
                "prod100": {"ratio_gap": [None] * 10}}}
notes = ("prod100 (every hidden neuron a product neuron): separate networks could not learn calc, B2, B3 or B4 at any rate (0.03, 0.1, 0.3) at the first (largest) size tried, 128 neurons, "
         "so no ratio exists; the sweep stopped a task's chain at its first failing size, so smaller sizes were not tried. Recorded as None (never). prod50 uses one hidden layer, rates 0.03 to 0.3.")
e = protocol.report("l16-004-product-neurons", res, notes=notes, agent="ladder16")
print(e["verdict"])
