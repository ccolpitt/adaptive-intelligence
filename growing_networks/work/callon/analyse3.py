"""analyse3.py : call006 (replication on 40 fresh starts, variants S and R) and call007 (chains, answers only).   20261216"""
import sys, os, json, collections
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "stepping")); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "swarm"))
import numpy as np, links as LK
med = np.median
LINKS = {(l["parent"], l["child"]): l for l in LK.build(os.path.join(HERE, "..", "stepping", "cal_all.json"))}
out = []; P = out.append
rng = np.random.RandomState(7)


def rows(fn):
    d = collections.defaultdict(lambda: collections.defaultdict(dict))
    for l in open(fn):
        r = json.loads(l); d[(r["parent"], r["child"])][r["arm"]][r["seed"]] = r
    return d


def gm_ci(v):
    v = np.log(np.array(v)); b = [v[rng.randint(0, len(v), len(v))].mean() for _ in range(2000)]
    return float(np.exp(v.mean())), float(np.exp(np.percentile(b, 2.5))), float(np.exp(np.percentile(b, 97.5)))


res = {"arms": {"links": {"ratio_B_over_A": [], "ratio_B_minus_C": [], "ratio_B_minus_Z": []}, "chains": {}}}
table = []
for var, fb, fz in (("S", "rows_Srep.jsonl", "rows_ZSrep.jsonl"), ("R", "rows_Rrep.jsonl", "rows_ZRrep.jsonl")):
    if not os.path.exists(fb) or not os.path.exists(fz): continue
    B = rows(fb); Z = rows(fz); P("## call006 variant %s, 40 fresh starts (13220-13259)" % var)
    P("| parent -> child | exposures to learn the child, medians: A nothing first / B parent first / C unrelated first / Z random block first | ratio B/A, geometric mean over starts (95% interval) | B/C | B/Z | starts where B needed fewer exposures than Z | parent pays for itself (share of starts) |\n|---|---|---|---|---|---|---|")
    lst = []
    for k, arms in sorted(B.items(), key=lambda kv: kv[0][1]):
        z = Z.get(k, {}).get("Z", {})
        seeds = sorted(set(arms["A"]) & set(arms["B"]) & set(arms["C"]) & set(z))
        if len(seeds) < 10: continue
        E = lambda a, src=arms: [src[a][s]["E"] for s in seeds]
        A_, B_, C_ = E("A"), E("B"), E("C"); Z_ = [z[s]["E"] for s in seeds]
        if med([arms["A"][s]["steps"] for s in seeds]) < 10: continue
        rb = [b / a for a, b in zip(A_, B_)]; g = gm_ci(rb)
        row = (k, med(A_), med(B_), med(C_), med(Z_), g, med(B_) / med(A_), med(C_) / med(A_), med(Z_) / med(A_), float(np.mean([b < zz for b, zz in zip(B_, Z_)])),
               float(np.mean([sum(arms["B"][s]["prior_E"]) + arms["B"][s]["E"] < arms["A"][s]["E"] for s in seeds])))
        lst.append(row)
        P("| %s -> %s | %d / %d / %d / %d | %.2f (%.2f to %.2f) | %.2f | %.2f | %.2f | %.2f |" % (k[0], k[1], row[1], row[2], row[3], row[4], g[0], g[1], g[2], row[2] / row[3], row[2] / row[4], row[9], row[10]))
    P("median over these %d links of B/A %.2f, C/A %.2f, Z/A %.2f; B/A minus C/A %.2f; B/A minus Z/A %.2f; links where the interval of B/A lies below 0.9: %d" % (
        len(lst), med([r[6] for r in lst]), med([r[7] for r in lst]), med([r[8] for r in lst]), med([r[6] - r[7] for r in lst]), med([r[6] - r[8] for r in lst]), sum(1 for r in lst if r[5][2] < 0.9)))
    P("links where B beats both C and Z by at least 0.1 of A's exposures (medians): %d of %d" % (sum(1 for r in lst if r[6] < r[7] - 0.1 and r[6] < r[8] - 0.1), len(lst)))
    if var == "S":
        res["arms"]["links"] = {"ratio_B_over_A": [r[6] for r in lst], "ratio_B_minus_C": [r[6] - r[7] for r in lst], "ratio_B_minus_Z": [r[6] - r[8] for r in lst]}
    table.append((var, lst))

# ---- call007
if os.path.exists("rows_chainsS.jsonl"):
    cb = collections.defaultdict(lambda: collections.defaultdict(dict))
    for l in open("rows_chainsS.jsonl"):
        r = json.loads(l); cb[r["chain"]][r["arm"]][r["seed"]] = r
    P("\n## call007 chains, answers only (variant S), starts 13200-13211; exposures at each position, medians; ratios against the same task alone")
    last_alone, last_ctrl, whole, grows = [], [], [], []
    for ch, arms in cb.items():
        if not all(x in arms for x in ("alone", "S", "ctrlS")): continue
        sd = sorted(set.intersection(*[set(arms[x]) for x in arms])); n = len(arms["alone"][sd[0]]["E"])
        col = lambda x, i: med([(arms[x][s]["E"][i] if arms[x][s]["E"][i] is not None else 10 ** 9) for s in sd])
        al = [col("alone", i) for i in range(n)]; ss = [col("S", i) for i in range(n)]; cc = [col("ctrlS", i) for i in range(n)]
        rat = [ss[i] / al[i] for i in range(n)]; ratc = [cc[i] / al[i] for i in range(n)]
        compS = med([sum(arms["S"][s]["compute"]) for s in sd]); compA = med([sum(arms["alone"][s]["compute"]) for s in sd]); memS = med([arms["S"][s]["params"] for s in sd]); memA = med([arms["alone"][s]["params"] for s in sd])
        P("  %s (%d starts)\n     alone %s\n     in chain, answers only %s\n     after unrelated, answers only %s\n     ratios chain/alone %s | unrelated/alone %s\n     whole chain: exposures ratio %.2f; learning compute ratio %.2f; memory ratio %.2f" % (
            ch, len(sd), [int(x) for x in al], [int(x) for x in ss], [int(x) for x in cc], ["%.2f" % x for x in rat], ["%.2f" % x for x in ratc], sum(ss) / sum(al), compS / compA, memS / memA))
        whole.append(sum(ss) / sum(al))
        if n >= 3 and al[-1] >= 100: last_alone.append(rat[-1]); last_ctrl.append(ss[-1] / cc[-1]); grows.append(float(rat[-1] < rat[1]))
    res["arms"]["chains"] = {"ratio_last_over_alone": last_alone, "ratio_last_over_unrelated": last_ctrl, "whole_chain_ratio": whole}
    P("chains with measurable last task: %d; median last/alone %.2f; median last/after-unrelated %.2f; largest whole-chain ratio %.2f; median whole-chain ratio %.2f; saving at last position larger than at position 2 in %d of %d" % (
        len(last_alone), med(last_alone), med(last_ctrl), max(whole), med(whole), int(sum(grows)), len(grows)))
json.dump(res, open("verdicts3_results.json", "w"), indent=1)
open("out3_summary.txt", "w").write("\n".join(out)); print("\n".join(out))
