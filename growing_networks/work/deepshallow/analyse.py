"""analyse.py NAME [NAME2 ...]: tables from results/NAME.jsonl (several files are pooled). Writes tables_NAME.md and results/NAME_summary.json."""
import sys, os, json, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
names = sys.argv[1:]
rows = []
for n in names:
    rows += [json.loads(l) for l in open(os.path.join(HERE, "results", n + ".jsonl"))]
KINDS = ["not_learned", "memorised", "lasting_memorised", "partial", "fragile_rule", "deep"]
by = collections.defaultdict(list)
for r in rows: by[r["rule"]].append(r)
def m(x): return float(np.mean(x)) if len(x) else float("nan")
out = ["| Rule of teaching | runs | not learned | memorised | lasting but memorised | partial | rule learned, fragile | deep | held-back accuracy above commonest (mean) | durability above commonest (mean) | exposures to learn (mean) | deep runs per 1,000 exposures | live neurons (mean) |", "|" + "---|" * 13]
summ = {"arms": {}}
for rule in sorted(by):
    R = by[rule]; n = len(R)
    sh = {k: sum(r["kind"] == k for r in R) / n for k in KINDS}
    ge = [r["G"] - r["c"] for r in R]; de = [r["D"] - r["d"] for r in R]
    E = [r["E"] + r["E_prep"] + r.get("E_widen", 0) for r in R]
    deep_per_k = sum(r["kind"] == "deep" for r in R) / max(sum(E), 1) * 1000
    tag = " (PRACTICE)" if R[0]["practice"] else ""
    out.append(f"| {rule}{tag} | {n} | " + " | ".join(f"{sh[k]:.2f}" for k in KINDS) + f" | {m(ge):.2f} | {m(de):.2f} | {m(E):.0f} | {deep_per_k:.3f} | {m([r['n_live'] for r in R]):.1f} |")
    summ["arms"][rule] = dict(share_deep=[int(r["kind"] == "deep") for r in R], share_fragile_rule=[int(r["kind"] == "fragile_rule") for r in R],
        share_later_learned=[int(all(r["later_learned"])) for r in R if "later_learned" in r], share_lasting_memorised=[int(r["kind"] == "lasting_memorised") for r in R],
        share_memorised_any=[int(r["kind"] in ("memorised", "lasting_memorised")) for r in R], G_excess=ge, D_excess=de, E=E)
if any("later_E" in r for r in rows):
    out += ["", "Later tasks (two, taught after the target, no practice of the target): share of runs where both were learned, mean exposures of the first and second later task, mean neurons added while teaching them", "", "| rule | runs | both later tasks learned | exposures first later task | exposures second later task | neurons added |", "|---|---|---|---|---|---|"]
    for rule in sorted(by):
        R = [r for r in by[rule] if "later_E" in r]
        if R: out.append(f"| {rule} | {len(R)} | {m([all(r['later_learned']) for r in R]):.2f} | {m([r['later_E'][0] for r in R]):.0f} | {m([r['later_E'][1] for r in R]):.0f} | {m([r['later_live_added'] for r in R]):.1f} |")
# by task for a few rules
tasks = sorted({r["target"] for r in rows})
out += ["", "Held-back accuracy above commonest / durability above commonest, mean by task (rows: rule; columns: task)", "", "| rule | " + " | ".join(tasks) + " |", "|" + "---|" * (len(tasks) + 1)]
for rule in sorted(by):
    cells = []
    for t in tasks:
        R = [r for r in by[rule] if r["target"] == t]
        cells.append(f"{m([r['G']-r['c'] for r in R]):.2f} / {m([r['D']-r['d'] for r in R]):.2f}" if R else "-")
    out.append(f"| {rule} | " + " | ".join(cells) + " |")
open(os.path.join(HERE, "tables_" + "_".join(names) + ".md"), "w").write("\n".join(out) + "\n")
json.dump(summ, open(os.path.join(HERE, "results", "_".join(names) + "_summary.json"), "w"))
print("\n".join(out))
