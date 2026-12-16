"""analyse_main.py: tables for emb002, emb004, emb005 from rows_main.json (seeds 13300-13309)."""
import sys, os, json; sys.dont_write_bytecode = True
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = json.load(open(os.path.join(H, "rows_main.json")))
arms = [a for a in "base d2 grow_d tied grow_tied frozen decay pull sep".split()]
seeds = sorted({int(k.split(":")[1]) for k in R})
def get(arm, f): return [f(R[f"{arm}:{s}"]) for s in seeds if f"{arm}:{s}" in R]
def med(v): return float(np.median(v)) if len(v) else float("nan")
out = {}
print("seeds", seeds)
print("%-10s %5s %7s %6s %10s %9s %8s %7s %7s %7s %7s" % ("arm", "n", "alltasks", "H", "expo_new", "ledger", "params", "held+", "order_in", "order_out", "slips"))
for a in arms:
    if not get(a, lambda r: 1): continue
    ok = get(a, lambda r: r["all_ok"] if "all_ok" in r else r["ok"] / 37)
    row = dict(n=len(ok), ok=float(np.mean(ok)), H=med(get(a, lambda r: r.get("H", 0) or 0)), expo=med(get(a, lambda r: r["expo_new"])), ledger=med(get(a, lambda r: r["ledger"])),
               params=med(get(a, lambda r: r["params"])), held=med(get(a, lambda r: r.get("held_above_maj", float("nan")))),
               oin=med(get(a, lambda r: r["struct"]["order_in"] if "struct" in r else float("nan"))), oout=med(get(a, lambda r: r["struct"]["order_out"] if "struct" in r else float("nan"))),
               slips=med(get(a, lambda r: r.get("slips", 0))))
    out[a] = row
    print("%-10s %5d %7.2f %6.0f %10.0f %9.2e %8.0f %7.3f %7.2f %7.2f %7.0f" % (a, row["n"], row["ok"], row["H"], row["expo"], row["ledger"], row["params"], row["held"], row["oin"], row["oout"], row["slips"]))
print("\nratios of the shared network (arm) to separate networks (medians over starts of per-start ratios)")
for a in arms[:-1]:
    if f"{a}:{seeds[0]}" not in R: continue
    e = [R[f"{a}:{s}"]["expo_new"] / R[f"sep:{s}"]["expo_new"] for s in seeds if f"{a}:{s}" in R and f"sep:{s}" in R]
    l = [R[f"{a}:{s}"]["ledger"] / R[f"sep:{s}"]["ledger"] for s in seeds if f"{a}:{s}" in R and f"sep:{s}" in R]
    m = [R[f"{a}:{s}"]["params"] / R[f"sep:{s}"]["params"] for s in seeds if f"{a}:{s}" in R and f"sep:{s}" in R]
    sec = [R[f"{a}:{s}"]["seconds"] / R[f"sep:{s}"]["seconds"] for s in seeds if f"{a}:{s}" in R and f"sep:{s}" in R]
    print("%-10s exposure ratio %.2f  learning compute ratio %.2f  memory ratio %.2f  seconds ratio %.2f  (n=%d)" % (a, med(e), med(l), med(m), med(sec), len(e)))
print("\nknown-pair percentiles (median over starts); control pairs true~off, false~on")
for a in arms[:-1]:
    if f"{a}:{seeds[0]}" not in R: continue
    g = lambda k: med(get(a, lambda r: r["struct"]["sym_pairs"][k]))
    c = lambda k: med(get(a, lambda r: r["struct"]["sym_controls"][k]))
    w = lambda k: med(get(a, lambda r: r["struct"]["word_pairs"].get(k, float("nan"))))
    print("%-10s true~on %.2f false~off %.2f | true~off %.2f false~on %.2f | and~or %.2f bigger~smaller %.2f true~false(words) %.2f" % (a, g("true~on"), g("false~off"), c("true~off"), c("false~on"), w("and~or"), w("bigger~smaller"), w("true~false")))
print("\nsteps to learn each task in arm base (median over starts) and held-back accuracy")
st = {}
for t in R[f"base:{seeds[0]}"]["steps"]:
    st[t] = med(get("base", lambda r: r["steps"][t]))
print(" ".join(f"{t}:{int(v)}" for t, v in st.items()))
json.dump(out, open(os.path.join(H, "tables_main.json"), "w"), indent=1)
