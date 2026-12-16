"""report_rep.py: reports emb006 (rows_main2.json) and emb008 (rows_need.json) and prints their tables."""
import sys, os, json; sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import numpy as np, protocol
H = os.path.dirname(os.path.abspath(__file__)); R = json.load(open(os.path.join(H, "rows_main2.json"))); seeds = sorted({int(k.split(":")[1]) for k in R})
g = lambda a, f: [f(R[f"{a}:{s}"]) for s in seeds]
arms = {}
for a in "base tied pull frozen".split():
    arms[a] = {k: g(a, lambda r, k=k: r[k]) for k in ["all_ok", "expo_new", "ledger", "params", "held_above_maj", "seconds"]}
    arms[a]["order_in"] = g(a, lambda r: r["struct"]["order_in"]); arms[a]["order_out"] = g(a, lambda r: r["struct"]["order_out"])
arms["sep"] = {k: g("sep", lambda r, k=k: r[k]) for k in ["expo_new", "ledger", "params", "seconds"]}
med = lambda a, k: float(np.median(arms[a][k]))
print("starts", len(seeds))
for a in arms: print(a, {k: round(med(a, k), 3) for k in arms[a]})
def paired(a, b, k):
    d = np.array(arms[a][k]) - np.array(arms[b][k]); return round(float(np.median(d)), 3), int((d < 0).sum()), int((d > 0).sum())
for a, b, k in [("tied", "base", "held_above_maj"), ("tied", "base", "order_in"), ("tied", "base", "expo_new"), ("base", "frozen", "order_in"), ("pull", "base", "held_above_maj"), ("pull", "base", "order_in"), ("base", "frozen", "expo_new"), ("pull", "base", "expo_new")]:
    print("paired", a, "-", b, k, paired(a, b, k), "(median difference, starts lower, starts higher)")
for k, nm in [("expo_new", "exposure"), ("ledger", "learning compute"), ("params", "memory"), ("seconds", "seconds")]:
    print(nm, "ratio base/sep", round(float(np.median(np.array(arms["base"][k]) / np.array(arms["sep"][k]))), 2))
rep = protocol.report("emb006-replicate-main", dict(arms=arms), notes="20 new starts 13320-13339; see handoff for paired counts", agent="embeddings"); print(rep["verdict"], rep["judge"])
N = json.load(open(os.path.join(H, "rows_need.json"))); ns = sorted({int(k.split(":")[1]) for k in N})
na = {a: {"order_in": [N[f"{a}:{s}"]["order_in"] for s in ns], "all_ok": [float(N[f"{a}:{s}"]["all_ok"]) for s in ns]} for a in ["equal_only", "less_only", "equal_then_less", "order_three", "none"]}
for a in na: print("need", a, "median order score", round(float(np.median(na[a]["order_in"])), 2), "min", round(min(na[a]["order_in"]), 2), "max", round(max(na[a]["order_in"]), 2), "all learned", np.mean(na[a]["all_ok"]))
rep = protocol.report("emb008-order-needs-order-tasks", dict(arms=na), notes="20 starts 13360-13379", agent="embeddings"); print(rep["verdict"], rep["judge"])
