"""report_main.py: writes the results of emb001, emb002, emb004, emb005 (verdicts computed by swarm/protocol.judge) and prints paired comparisons."""
import sys, os, json; sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import numpy as np, protocol
H = os.path.dirname(os.path.abspath(__file__)); R = json.load(open(os.path.join(H, "rows_main.json"))); seeds = sorted({int(k.split(":")[1]) for k in R})
g = lambda a, f: [f(R[f"{a}:{s}"]) for s in seeds]
M = json.load(open(os.path.join(H, "measures_check.json")))["lists"]
protocol.report("emb001-measures-known-cases", dict(arms={"thermometer": {"order": M["order"]["thermometer"]}, "random": {"order": M["order"]["random"]}, "thermometer_noisy": {"order": M["order"]["thermometer_noisy"]},
    "copies": {"pair": M["pair"]["copies"]}, "random_pair": {"pair": M["pair"]["random_pair"]}}), notes="Order score: thermometer 1.0; noisy thermometer 0.44 +- 0.19; random 0.00 +- 0.19 per start (28 pairs), so a single start needs about 0.4 to be believed and a median over 10 starts about 0.1. Pair percentile: copies 0.99; random pair 0.51 +- 0.28 per start, so a single pair in a single start says little; judge by median over 10 starts.", agent="embeddings")
arms_all = {a: {k: g(a, lambda r, k=k: r[k]) for k in ["all_ok", "expo_new", "ledger", "params", "held_above_maj", "seconds"]} for a in "base d2 grow_d tied grow_tied frozen decay pull".split()}
for a in arms_all:
    arms_all[a]["order_in"] = g(a, lambda r: r["struct"]["order_in"]); arms_all[a]["order_out"] = g(a, lambda r: r["struct"]["order_out"])
arms_all["sep"] = {k: g("sep", lambda r, k=k: r[k]) for k in ["expo_new", "ledger", "params", "seconds"]}
arms2 = dict(arms_all); arms2["true_on_base"] = {"pct": g("base", lambda r: r["struct"]["sym_pairs"]["true~on"])}; arms2["true_off_base"] = {"pct": g("base", lambda r: r["struct"]["sym_controls"]["true~off"])}
n2 = ("Median over 10 starts, base arm: order score of the input numbers 0 to 7 = %.2f (random 0.0 +- 0.19; frozen random vectors %.2f); true~on percentile %.2f (needed 0.75), true~off control %.2f. The network learned all 37 tasks on 10 of 10 starts. Order emerged; the true~on likeness did not." %
      (np.median(arms_all["base"]["order_in"]), np.median(arms_all["frozen"]["order_in"]), np.median(arms2["true_on_base"]["pct"]), np.median(arms2["true_off_base"]["pct"])))
protocol.report("emb002-space-forms", dict(arms=arms2), notes=n2, agent="embeddings")
protocol.report("emb004-rules-that-shape-the-space", dict(arms=arms_all), notes="See handoff for the paired comparisons.", agent="embeddings")
protocol.report("emb005-shared-vs-separate", dict(arms=arms_all), notes="learning compute ratio (formula) about 150; exposure ratio about 2.1; memory ratio about 1.6; seconds ratio about 9.", agent="embeddings")
def paired(a, b, f):
    d = np.array([f(R[f"{a}:{s}"]) - f(R[f"{b}:{s}"]) for s in seeds]); return float(np.median(d)), int((d < 0).sum()), int((d > 0).sum())
print("paired (median difference, starts where first is lower, starts where first is higher)")
for a, b, k, f in [("tied", "base", "expo_new", lambda r: r["expo_new"]), ("tied", "base", "held+", lambda r: r["held_above_maj"]), ("tied", "base", "order_in", lambda r: r["struct"]["order_in"]),
                   ("grow_d", "d2", "expo_new", lambda r: r["expo_new"]), ("base", "frozen", "expo_new", lambda r: r["expo_new"]), ("base", "frozen", "order_in", lambda r: r["struct"]["order_in"]),
                   ("pull", "base", "held+", lambda r: r["held_above_maj"]), ("pull", "base", "order_in", lambda r: r["struct"]["order_in"]), ("pull", "base", "expo_new", lambda r: r["expo_new"]),
                   ("decay", "base", "expo_new", lambda r: r["expo_new"]), ("grow_d", "base", "expo_new", lambda r: r["expo_new"]), ("grow_tied", "base", "held+", lambda r: r["held_above_maj"]),
                   ("d2", "base", "held+", lambda r: r["held_above_maj"])]:
    print(a, "vs", b, k, paired(a, b, f))
