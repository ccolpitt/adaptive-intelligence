"""analyse.py ROWS.jsonl OUTPREFIX : per-link table, groups, chains, quick test, result lists for the registered predictions.  20261216"""
import sys, os, json, collections
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, links as LK

rows = [json.loads(l) for l in open(sys.argv[1])]
pre = sys.argv[2]
by = collections.defaultdict(dict)
for r in rows: by[(r["parent"], r["child"])].setdefault(r["arm"], {})[r["seed"]] = r
LINKS = {(l["parent"], l["child"]): l for l in LK.build()}
med = lambda v: float(np.median(v)) if len(v) else None


def arm_stats(d, seeds):
    g = lambda k: [d[s][k] for s in seeds if d[s].get(k) is not None]
    return dict(E=med(g("E")), steps=med([d[s]["steps"] for s in seeds]), ok=float(np.mean([d[s]["ok"] for s in seeds])), Z=med(g("head_start_acc")),
                G=med(g("heldback_acc")), D=med(g("durability")), R=med(g("relearn_saving")), Eagain=med(g("E_again")), comp=med(g("child_compute")), hid=med(g("hidden_after")),
                probe=med(g("probe_loss")), copy=med(g("copy_loss")), commonest=med(g("commonest_share")), prior=med([sum(d[s]["prior_E"]) for s in seeds]))


table = []
for key, arms in by.items():
    if not all(a in arms for a in ("A", "B", "C")): continue
    seeds = sorted(set(arms["A"]) & set(arms["B"]) & set(arms["C"]))
    if len(seeds) < 3: continue
    lk = LINKS[key]; S = {a: arm_stats(arms[a], seeds) for a in ("A", "B", "C")}
    A, B, C = S["A"], S["B"], S["C"]
    pairH = lambda X: [1 - arms[X][s]["E"] / arms["A"][s]["E"] for s in seeds if arms["A"][s]["E"] > 0]
    pays = lambda X: float(np.mean([arms[X][s]["prior_E"][-1] + arms[X][s]["E"] < arms["A"][s]["E"] for s in seeds]))
    pays = lambda X: float(np.mean([sum(arms[X][s]["prior_E"]) + arms[X][s]["E"] < arms["A"][s]["E"] for s in seeds]))
    row = dict(parent=key[0], child=key[1], c=lk["c"], skill=lk["skill"], kind=lk["kind"], layout=lk["layout"], q=lk["qs"], n=len(seeds),
               A=A, B=B, C=C, H_B=med(pairH("B")), H_C=med(pairH("C")), pays_B=pays("B"), pays_C=pays("C"),
               ratio_B=B["E"] / A["E"] if A["E"] else None, ratio_C=C["E"] / A["E"] if A["E"] else None,
               floor=A["steps"] < 10, ok_all=min(S[a]["ok"] for a in S))
    if "chain" in arms:
        cs = sorted(set(arms["chain"]) & set(seeds))
        if len(cs) >= 3:
            row["chain"] = arm_stats(arms["chain"], cs); row["chain_tasks"] = lk["chain"]
            row["chain_ratio_A"] = row["chain"]["E"] / A["E"] if A["E"] else None
            row["chain_ratio_B"] = row["chain"]["E"] / B["E"] if B["E"] else None
            row["H_chain"] = med([1 - arms["chain"][s]["E"] / arms["A"][s]["E"] for s in cs if arms["A"][s]["E"] > 0])
            row["chain_prior_E"] = [med([arms["chain"][s]["prior_E"][i] for s in cs]) for i in range(len(lk["chain"]))]
    # quick test (per seed): alarm when the probe loss is under 0.8 times that of a network taught nothing, or under 0.2*ln2
    pa = [arms["B"][s]["probe_loss"] for s in seeds]; p0 = [arms["A"][s]["probe_loss"] for s in seeds]
    row["probe_rel"] = float(np.mean([a < 0.8 * b for a, b in zip(pa, p0)]))
    row["probe_abs"] = float(np.mean([min(arms["B"][s]["probe_loss"], arms["B"][s]["copy_loss"]) < 0.2 * 0.6931 for s in seeds]))
    row["probe_lower"] = float(np.mean([a < b for a, b in zip(pa, p0)]))
    row["dur_gain_B"] = (B["D"] or 0) - (A["D"] or 0); row["dur_gain_C"] = (C["D"] or 0) - (A["D"] or 0)
    row["R_gain_B"] = (B["R"] or 0) - (A["R"] or 0)
    row["class"] = "too easy to measure" if row["floor"] else ("helps a lot" if row["ratio_B"] < 0.5 else "helps a little" if row["ratio_B"] < 0.8 else "no change" if row["ratio_B"] <= 1.25 else "hurts")
    table.append(row)
json.dump(table, open(pre + "_table.json", "w"), indent=1)

meas = [r for r in table if not r["floor"]]
res = {"arms": {"links": {
    "ratio_B_over_A": [r["ratio_B"] for r in meas], "helped_B": [1.0 if r["ratio_B"] < 0.8 else 0.0 for r in meas],
    "ratio_B_minus_C": [r["ratio_B"] - r["ratio_C"] for r in meas], "hurt_B": [1.0 if r["ratio_B"] > 1.25 else 0.0 for r in meas],
    "durability_gain_B_minus_A": [r["dur_gain_B"] for r in meas]}}}
hl = [r for r in meas if r["ratio_B"] < 0.8]
res["arms"]["links"]["probe_lower_on_helped"] = [r["probe_lower"] for r in hl] or [0, 0, 0]
res["arms"]["links"]["below_threshold_on_helped"] = [r["probe_abs"] for r in hl] or [0, 0, 0]
ch = [r for r in table if "chain" in r and not r["floor"]]
res["arms"]["chains"] = {"ratio_chain_over_B": [r["chain_ratio_B"] for r in ch], "ratio_chain_over_A": [r["chain_ratio_A"] for r in ch]}
json.dump(res, open(pre + "_results.json", "w"), indent=1)


def f(x, p=2): return "-" if x is None else (("%." + str(p) + "f") % x)


with open(pre + "_table.md", "w") as o:
    o.write("| parent -> child | child's skill | kind of link; how inputs line up | questions | exposures to learn child: A / B / C (medians) | ratio B/A; C/A | forward help H(B) median per start; pays for itself (share of starts) | head start Z (B minus A, share of questions right before shown) | held-back accuracy A / B (commonest answer) | durability A / B / C | relearning saving A / B | class |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    for r in sorted(table, key=lambda r: (r["skill"], r["child"])):
        o.write("| %s -> %s (C: %s) | %s | %s; %s | %d | %s / %s / %s | %s; %s | %s; %s | %s | %s / %s (%s) | %s / %s / %s | %s / %s | %s |\n" % (
            r["parent"], r["child"], r["c"], r["skill"], r["kind"], r["layout"], r["q"], f(r["A"]["E"], 0), f(r["B"]["E"], 0), f(r["C"]["E"], 0), f(r["ratio_B"]), f(r["ratio_C"]),
            f(r["H_B"]), f(r["pays_B"]), f((r["B"]["Z"] or 0) - (r["A"]["Z"] or 0)), f(r["A"]["G"]), f(r["B"]["G"]), f(r["A"]["commonest"]),
            f(r["A"]["D"]), f(r["B"]["D"]), f(r["C"]["D"]), f(r["A"]["R"]), f(r["B"]["R"]), r["class"]))

summ = []
cls = collections.Counter(r["class"] for r in table); summ.append("classes: %s; links %d, starts per link %s" % (dict(cls), len(table), sorted({r["n"] for r in table})))
summ.append("median ratio B/A %.2f; C/A %.2f over %d measurable links" % (np.median([r["ratio_B"] for r in meas]), np.median([r["ratio_C"] for r in meas]), len(meas)))
summ.append("median durability A %.2f, B %.2f, C %.2f" % tuple(np.median([r[a]["D"] or 0 for r in meas]) for a in "ABC"))
summ.append("median relearning saving A %.2f, B %.2f" % tuple(np.median([r[a]["R"] or 0 for r in meas]) for a in "AB"))
summ.append("links where B beats C by >20%% of A's exposures: %d of %d" % (sum(1 for r in meas if r["ratio_C"] - r["ratio_B"] > 0.2), len(meas)))


def group(name, fn):
    g = collections.defaultdict(list)
    for r in meas: g[fn(r)].append(r)
    summ.append("\nBy " + name + ":")
    for k, v in sorted(g.items(), key=lambda kv: str(kv[0])):
        summ.append("  %-60s links %2d  median ratio B/A %.2f  median ratio C/A %.2f  helps (ratio<0.8) %d  hurts (>1.25) %d  median durability gain B-A %+.2f" % (
            k, len(v), np.median([x["ratio_B"] for x in v]), np.median([x["ratio_C"] for x in v]), sum(x["ratio_B"] < 0.8 for x in v), sum(x["ratio_B"] > 1.25 for x in v), np.median([x["dur_gain_B"] for x in v])))
group("kind of link", lambda r: r["kind"]); group("how inputs line up", lambda r: r["layout"])
group("size of child (questions)", lambda r: "<=16" if r["q"] <= 16 else "17-64" if r["q"] <= 64 else "65-256" if r["q"] <= 256 else ">256")
group("exposures of child alone, A", lambda r: "<100" if r["A"]["E"] < 100 else "100-1000" if r["A"]["E"] < 1000 else "1000-10000" if r["A"]["E"] < 10000 else ">=10000")
group("skill of child", lambda r: r["skill"])
group("parent's exposures alone vs child's (parent smaller)", lambda r: "parent <= 0.5 x child" if LINKS[(r["parent"], r["child"])]["calE_parent"] <= 0.5 * LINKS[(r["parent"], r["child"])]["calE_child"] else "parent > 0.5 x child")
summ.append("\nChains (whole chain first):")
for r in ch:
    summ.append("  %s: E child A %s, B %s, whole chain %s; exposures of each earlier task given the ones before: %s; durability A/B/chain %s/%s/%s" % (
        " -> ".join(r["chain_tasks"] + [r["child"]]), f(r["A"]["E"], 0), f(r["B"]["E"], 0), f(r["chain"]["E"], 0), r["chain_prior_E"], f(r["A"]["D"]), f(r["B"]["D"]), f(r["chain"]["D"])))
# quick test confusion: bank map says every link helps
for nm, key in (("probe loss under 0.8 x that of an untaught network", "probe_rel"), ("copy or probe loss under 0.2 ln 2 (finding P1 threshold)", "probe_abs")):
    tp = sum(1 for r in meas if r[key] >= 0.5 and r["ratio_B"] < 0.8); fa = sum(1 for r in meas if r[key] >= 0.5 and r["ratio_B"] >= 0.8)
    mi = sum(1 for r in meas if r[key] < 0.5 and r["ratio_B"] < 0.8); tn = sum(1 for r in meas if r[key] < 0.5 and r["ratio_B"] >= 0.8)
    summ.append("Quick test (%s; alarm if on half the starts or more): hits %d, false alarms %d, misses %d, correct quiet %d" % (nm, tp, fa, mi, tn))
nh = sum(1 for r in meas if r["ratio_B"] < 0.8)
summ.append("Bank map (every link builds on its parent): predicts help on all %d measurable links; hits %d, false alarms %d, misses 0" % (len(meas), nh, len(meas) - nh))
x = np.array([r["A"]["probe"] - r["B"]["probe"] for r in meas]); y = np.array([1 - r["ratio_B"] for r in meas])
def spearmanr(a,b):
    ra=np.argsort(np.argsort(a)).astype(float); rb=np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra,rb)[0,1]), float('nan')
summ.append("Spearman correlation across links between (probe loss untaught minus probe loss after parent) and measured saving (1 - ratio B/A): %.2f (p=%.3f)" % spearmanr(x, y))
open(pre + "_summary.txt", "w").write("\n".join(summ))
print("\n".join(summ))
