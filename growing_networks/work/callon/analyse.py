"""analyse.py : tables for call001 (links), call002 (chains), call003 (controls), and the comparison with finding Q1.   20261216
usage: analyse.py [rows_R.jsonl rows_F.jsonl rows_O.jsonl rows_chains.jsonl OUTPREFIX]  (defaults in this folder)"""
import sys, os, json, collections
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "stepping"))
import numpy as np
import links as LK
a = sys.argv[1:]
FR, FF, FO, FC, PRE = (a + [None] * 5)[:5] if a else ("rows_R.jsonl", "rows_F.jsonl", "rows_O.jsonl", "rows_chains.jsonl", "out")
PRE = PRE or "out"
LINKS = {(l["parent"], l["child"]): l for l in LK.build(os.path.join(HERE, "..", "stepping", "cal_all.json"))}
med = lambda v: float(np.median(v)) if len(v) else None
f2 = lambda x, p=2: "-" if x is None else (("%." + str(p) + "f") % x)


def load(fn):
    by = collections.defaultdict(dict)
    if not os.path.exists(fn): return by
    for l in open(fn):
        r = json.loads(l); by[(r["parent"], r["child"])].setdefault(r["arm"], {})[r["seed"]] = r
    return by


def stats(by, name):
    """per-link statistics, same definitions as stepping/analyse.py; returns dict key -> row"""
    out = {}
    for key, arms in by.items():
        need = ("A", "B", "C") if "A" in arms else ("B", "C")
        if not all(x in arms for x in need): continue
        seeds = sorted(set.intersection(*[set(arms[x]) for x in need]))
        if len(seeds) < 3: continue
        g = lambda x, k: [arms[x][s][k] for s in seeds if arms[x][s].get(k) is not None]
        row = dict(key=key, n=len(seeds), seeds=seeds)
        for x in need:
            row[x] = dict(E=med(g(x, "E")), steps=med(g(x, "steps")), ok=float(np.mean(g(x, "ok"))), G=med(g(x, "heldback_acc")), D=med(g(x, "durability")),
                          R=med(g(x, "relearn_saving")), comm=med(g(x, "commonest_share")), comp=med(g(x, "child_compute")), prior=med([sum(arms[x][s]["prior_E"]) for s in seeds]),
                          priorcomp=med([sum(arms[x][s]["prior_compute"]) for s in seeds]), par=med(g(x, "params_child")), parp=med(g(x, "params_prior")),
                          oldin=med(g(x, "w_old_share_in")), vold=med(g(x, "v_old_share")))
        if "A" in arms:
            A = row["A"]
            row["ratio_B"] = row["B"]["E"] / A["E"] if A["E"] else None; row["ratio_C"] = row["C"]["E"] / A["E"] if A["E"] else None
            pairs = lambda x: [arms[x][s]["E"] / arms["A"][s]["E"] for s in seeds if arms["A"][s]["E"] > 0]
            row["H_B"] = med([1 - v for v in pairs("B")]); row["H_C"] = med([1 - v for v in pairs("C")])
            row["B_lt_C"] = float(np.mean([arms["B"][s]["E"] < arms["C"][s]["E"] for s in seeds]))
            row["pays_B"] = float(np.mean([sum(arms["B"][s]["prior_E"]) + arms["B"][s]["E"] < arms["A"][s]["E"] for s in seeds]))
            row["pays_C"] = float(np.mean([sum(arms["C"][s]["prior_E"]) + arms["C"][s]["E"] < arms["A"][s]["E"] for s in seeds]))
            row["floor"] = A["steps"] < 10
            row["comp_ratio_B"] = (row["B"]["priorcomp"] + row["B"]["comp"]) / (row["B"]["priorcomp"] + A["comp"]) if A["comp"] else None
            row["mem_ratio_B"] = (row["B"]["parp"] + row["B"]["par"]) / (row["B"]["parp"] + A["par"]) if A["par"] else None
            row["dur_gain_B"] = (row["B"]["D"] or 0) - (A["D"] or 0); row["dur_gain_C"] = (row["C"]["D"] or 0) - (A["D"] or 0)
            row["informs"] = bool((not row["floor"]) and row["ratio_B"] < 0.8 and row["ratio_B"] < row["ratio_C"] - 0.1 and row["B_lt_C"] >= 0.75)
            row["helped"] = bool(row["ratio_B"] < 0.8); row["hurt"] = bool(row["ratio_B"] > 1.25)
            if "chain" in arms:
                cs = sorted(set(arms["chain"]) & set(seeds))
                if len(cs) >= 3:
                    row["chainE"] = med([arms["chain"][s]["E"] for s in cs]); row["chain_ratio_A"] = row["chainE"] / A["E"] if A["E"] else None
                    row["chain_prior"] = [med([arms["chain"][s]["prior_E"][i] for s in cs]) for i in range(len(arms["chain"][cs[0]]["prior_E"]))]
        out[key] = row
    return out


R = stats(load(FR), "R"); Fv = stats(load(FF), "F"); O = stats(load(FO), "O")

# ---- Q1 numbers for the same links, recomputed with the same definitions from stepping's rows
Q = {}
qb = load(os.path.join(HERE, "..", "stepping", "rows_main.jsonl"))
for key, arms in qb.items():
    seeds = sorted(set(arms["A"]) & set(arms["B"]) & set(arms["C"]))
    A = med([arms["A"][s]["E"] for s in seeds]); B = med([arms["B"][s]["E"] for s in seeds]); C = med([arms["C"][s]["E"] for s in seeds])
    stepsA = med([arms["A"][s]["steps"] for s in seeds])
    rb, rc = B / A, C / A; blc = float(np.mean([arms["B"][s]["E"] < arms["C"][s]["E"] for s in seeds]))
    Q[key] = dict(ratio_B=rb, ratio_C=rc, floor=stepsA < 10, informs=bool(stepsA >= 10 and rb < 0.8 and rb < rc - 0.1 and blc >= 0.75), helped=rb < 0.8, hurt=rb > 1.25, D_B=med([arms["B"][s]["durability"] for s in seeds]), D_A=med([arms["A"][s]["durability"] for s in seeds]))

meas = [r for k, r in R.items() if not r["floor"]]
q1meas = [k for k, q in Q.items() if not q["floor"]]
common = [k for k in R if k in Q and not Q[k]["floor"] and not R[k]["floor"]]
res = {"arms": {"links": {}, "chains": {}}}
L = res["arms"]["links"]
L["ratio_B_over_A"] = [r["ratio_B"] for r in meas]; L["ratio_B_minus_C"] = [r["ratio_B"] - r["ratio_C"] for r in meas]
L["helped_B"] = [float(r["helped"]) for r in meas]; L["hurt_B"] = [float(r["hurt"]) for r in meas]; L["pays_B"] = [r["pays_B"] for r in meas]
L["durability_R"] = [r["B"]["D"] for r in meas]
L["ratio_F_minus_R"] = [Fv[k]["B"]["E"] / R[k]["A"]["E"] - R[k]["ratio_B"] for k in Fv if k in R and not R[k]["floor"]]
L["durability_gain_O"] = [O[k]["dur_gain_B"] for k in O if not O[k]["floor"]]

summ = []
S = summ.append
S("# call001 summary (variant R; %d links, %d measurable by my learner's own floor (alone needs at least 10 steps); %d of Q1's %d measurable links are measurable here)" % (len(R), len(meas), len(common), len(q1meas)))
S("starts per link: %s" % sorted({r["n"] for r in R.values()}))
S("median ratio B/A %.2f; C/A %.2f (reading learner)   | Q1 learner on its own measurable links: B/A %.2f, C/A %.2f" % (np.median([r["ratio_B"] for r in meas]), np.median([r["ratio_C"] for r in meas]), np.median([Q[k]["ratio_B"] for k in q1meas]), np.median([Q[k]["ratio_C"] for k in q1meas])))
S("links with B/A < 0.8: reading %d of %d | Q1 %d of %d" % (sum(r["helped"] for r in meas), len(meas), sum(Q[k]["helped"] for k in q1meas), len(q1meas)))
S("links with B/A > 1.25: reading %d of %d | Q1 %d of %d" % (sum(r["hurt"] for r in meas), len(meas), sum(Q[k]["hurt"] for k in q1meas), len(q1meas)))
S("links where A informs B (B/A<0.8, B/A < C/A - 0.1, and B beat C on at least 3/4 of starts): reading %d of %d | Q1 %d of %d" % (sum(r["informs"] for r in meas), len(meas), sum(Q[k]["informs"] for k in q1meas), len(q1meas)))
S("on the %d links measurable in both: informs in reading %d, in Q1 %d, in both %d" % (len(common), sum(R[k]["informs"] for k in common), sum(Q[k]["informs"] for k in common), sum(R[k]["informs"] and Q[k]["informs"] for k in common)))
S("changed to informs (not in Q1): %s" % [("%s->%s" % k) for k in common if R[k]["informs"] and not Q[k]["informs"]])
S("lost (informs in Q1, not now): %s" % [("%s->%s" % k) for k in common if Q[k]["informs"] and not R[k]["informs"]])
S("parent pays for itself in exposures on at least half the starts: %d of %d" % (sum(r["pays_B"] >= 0.5 for r in meas), len(meas)))
S("median learning compute ratio (parent+child on one network over parent+child as separate networks; below 1 is cheaper): %.2f; median memory ratio (numbers stored): %.2f" % (np.median([r["comp_ratio_B"] for r in meas if r["comp_ratio_B"]]), np.median([r["mem_ratio_B"] for r in meas if r["mem_ratio_B"]])))
S("median durability after three later tasks, locked network: A %.2f, B %.2f, C %.2f" % tuple(np.median([r[x]["D"] for r in meas]) for x in "ABC"))
S("median held-back accuracy A %.2f / B %.2f (commonest answer share %.2f); links where A is at most 0.1 above commonest: %d of %d" % (np.median([r["A"]["G"] or 0 for r in meas]), np.median([r["B"]["G"] or 0 for r in meas]), np.median([r["A"]["comm"] or 0 for r in meas]), sum(1 for r in meas if (r["A"]["G"] or 0) <= (r["A"]["comm"] or 0) + 0.1), len(meas)))
S("failed to learn (not ok) in arm B on %d links, arm A on %d links" % (sum(r["B"]["ok"] < 1 for r in R.values()), sum(r["A"]["ok"] < 1 for r in R.values())))
S("")
S("# call003 controls (links measurable by variant R)")
if Fv:
    kk = [k for k in Fv if k in R and not R[k]["floor"]]
    S("variant F (cannot read; locked): median B/A %.2f, C/A %.2f over %d links; variant R: median B/A %.2f (same links)" % (
        np.median([Fv[k]["B"]["E"] / R[k]["A"]["E"] for k in kk]), np.median([Fv[k]["C"]["E"] / R[k]["A"]["E"] for k in kk]), len(kk), np.median([R[k]["ratio_B"] for k in kk])))
    S("links where R's B/A is at least 0.2 lower than F's: %d of %d; links where F is at least 0.2 lower: %d" % (
        sum(1 for k in kk if Fv[k]["B"]["E"] / R[k]["A"]["E"] - R[k]["ratio_B"] >= 0.2), len(kk), sum(1 for k in kk if R[k]["ratio_B"] - Fv[k]["B"]["E"] / R[k]["A"]["E"] >= 0.2)))
if O:
    mo = [r for r in O.values() if not r["floor"]]
    S("variant O (reads, nothing locked): median B/A %.2f, C/A %.2f; informs on %d of %d links; durability A %.2f / B %.2f / C %.2f; median gain B-A %+.2f; relearning saving A %.2f / B %.2f; failed to learn in B on %d links" % (
        np.median([r["ratio_B"] for r in mo]), np.median([r["ratio_C"] for r in mo]), sum(r["informs"] for r in mo), len(mo), *[np.median([r[x]["D"] or 0 for r in mo]) for x in "ABC"], np.median([r["dur_gain_B"] for r in mo]),
        np.median([r["A"]["R"] or 0 for r in mo]), np.median([r["B"]["R"] or 0 for r in mo]), sum(r["B"]["ok"] < 1 for r in O.values())))
    S("links where durability in O is at least 0.1 above A in arm B: %d of %d (and above arm C by 0.1: %d)" % (sum(1 for r in mo if r["dur_gain_B"] >= 0.1), len(mo), sum(1 for r in mo if (r["B"]["D"] or 0) - (r["C"]["D"] or 0) >= 0.1)))

# ---- by kind
def group(name, fn):
    g = collections.defaultdict(list)
    for r in meas: g[fn(r)].append(r)
    S("\nBy " + name + ":")
    for k, v in sorted(g.items(), key=lambda kv: str(kv[0])):
        S("  %-62s links %2d  median B/A %.2f  C/A %.2f  informs %d  hurts %d" % (k, len(v), np.median([x["ratio_B"] for x in v]), np.median([x["ratio_C"] for x in v]), sum(x["informs"] for x in v), sum(x["hurt"] for x in v)))
group("kind of link", lambda r: LINKS[r["key"]]["kind"]); group("how inputs line up", lambda r: LINKS[r["key"]]["layout"])
group("skill of child", lambda r: LINKS[r["key"]]["skill"])
group("parent's exposures alone vs child's", lambda r: "parent <= 0.5 x child" if LINKS[r["key"]]["calE_parent"] <= 0.5 * LINKS[r["key"]]["calE_child"] else "parent > 0.5 x child")

# ---- chains (call002)
if os.path.exists(FC):
    cb = collections.defaultdict(lambda: collections.defaultdict(dict))
    for l in open(FC):
        r = json.loads(l); cb[r["chain"]][r["arm"]][r["seed"]] = r
    S("\n# call002 chains: exposures of the task at each position, medians over starts; ratio = chain network over the same task alone")
    last_alone, last_ctrl, grows, rows = [], [], [], []
    for ch, arms in cb.items():
        if not all(x in arms for x in ("alone", "R", "F", "ctrl")): continue
        sd = sorted(set.intersection(*[set(arms[x]) for x in arms]))
        n = len(arms["alone"][sd[0]]["E"]); tasks = arms["alone"][sd[0]]["tasks"]
        def col(x, i):
            v = [arms[x][s]["E"][i] for s in sd]
            return med([e if e is not None else 10 ** 9 for e in v])
        al = [col("alone", i) for i in range(n)]; rr = [col("R", i) for i in range(n)]; ff = [col("F", i) for i in range(n)]; cc = [col("ctrl", i) for i in range(n)]
        rat = [rr[i] / al[i] if al[i] else None for i in range(n)]; ratf = [ff[i] / al[i] if al[i] else None for i in range(n)]; ratc = [cc[i] / al[i] if al[i] else None for i in range(n)]
        # cost over the whole chain, in exposures and compute (ledger), against separate networks
        totR = sum(rr); totA = sum(al)
        compR = med([sum(arms["R"][s]["compute"]) for s in sd]); compA = med([sum(arms["alone"][s]["compute"]) for s in sd])
        memR = med([arms["R"][s]["params"] for s in sd]); memA = med([arms["alone"][s]["params"] for s in sd])
        S("  %s (%d starts)" % (ch, len(sd)))
        S("     exposures alone      %s" % [int(x) for x in al]); S("     in chain, reading    %s" % [int(x) for x in rr]); S("     in chain, no reading %s" % [int(x) for x in ff]); S("     after unrelated      %s" % [int(x) for x in cc])
        S("     ratios reading/alone %s | no reading/alone %s | unrelated/alone %s" % ([f2(x) for x in rat], [f2(x) for x in ratf], [f2(x) for x in ratc]))
        S("     whole chain: exposures %d against %d as separate networks (ratio %.2f); learning compute ratio %.2f; memory ratio %.2f" % (totR, totA, totR / totA, compR / compA, memR / memA))
        if n >= 3 and al[-1] >= 100:
            last_alone.append(rat[-1]); last_ctrl.append(rr[-1] / cc[-1]); grows.append(float(rat[-1] < rat[1]))
        rows.append(dict(chain=ch, ratios=rat, ratios_F=ratf, ratios_ctrl=ratc, whole=totR / totA, compratio=compR / compA, memratio=memR / memA))
    res["arms"]["chains"] = {"ratio_last_over_alone": last_alone, "ratio_last_over_unrelated": last_ctrl, "saving_grows": grows}
    json.dump(rows, open(PRE + "_chains.json", "w"), indent=1)
    S("chains with a measurable last task (alone at least 100 exposures): %d; median last/alone %.2f; median last/after-unrelated %.2f; share where last position saves more than position 2: %.2f" % (len(last_alone), np.median(last_alone) if last_alone else float("nan"), np.median(last_ctrl) if last_ctrl else float("nan"), np.mean(grows) if grows else float("nan")))

# ---- table of links
with open(PRE + "_table.md", "w") as o:
    o.write("| parent -> child (C: unrelated task) | child's skill | kind of link; how inputs line up | questions | exposures to learn the child, medians: A nothing first / B parent first / C unrelated first | ratio B/A; C/A (Q1 learner: B/A; C/A) | starts where B needed fewer exposures than C | parent plus child cost fewer exposures than child alone (share of starts) | learning compute ratio; memory ratio | held-back accuracy A / B (commonest answer) | A informs B now; in Q1 |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
    for r in sorted(R.values(), key=lambda r: (LINKS[r["key"]]["skill"], r["key"][1])):
        k = r["key"]; lk = LINKS[k]; q = Q.get(k)
        o.write("| %s -> %s (C: %s) | %s | %s; %s | %d | %s / %s / %s | %s; %s (%s; %s) | %s | %s | %s; %s | %s / %s (%s) | %s; %s |\n" % (
            k[0], k[1], lk["c"], lk["skill"], lk["kind"], lk["layout"], lk["qs"], f2(r["A"]["E"], 0), f2(r["B"]["E"], 0), f2(r["C"]["E"], 0), f2(r["ratio_B"]), f2(r["ratio_C"]),
            f2(q["ratio_B"]) if q else "-", f2(q["ratio_C"]) if q else "-", f2(r["B_lt_C"]), f2(r["pays_B"]), f2(r["comp_ratio_B"]), f2(r["mem_ratio_B"]), f2(r["A"]["G"]), f2(r["B"]["G"]), f2(r["A"]["comm"]),
            "too easy to measure" if r["floor"] else ("YES" if r["informs"] else "no"), ("too easy" if q and q["floor"] else "YES" if q and q["informs"] else "no") if q else "-"))
open(PRE + "_summary.txt", "w").write("\n".join(summ))
json.dump(res, open(PRE + "_results.json", "w"), indent=1)
print("\n".join(summ))
