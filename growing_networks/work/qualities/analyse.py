"""analyse.py NAME: tables and correlations from results/NAME.jsonl. Writes results/NAME_summary.json and tables_NAME.md. Writes nothing else.
Spearman correlation = Pearson correlation of the ranks (ties get the mean rank). 'rho' always names the pair of quantities."""
import sys, os, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
name = sys.argv[1]
rows = [json.loads(l) for l in open(os.path.join(HERE, "results", name + ".jsonl"))]
SETS = [s for s in ["arith", "count", "grid", "bracket"] if any(r["set"] == s for r in rows)]


def ranks(x):
    x = np.asarray(x, float); o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1: r[m] = r[m].mean()
    return r


def rho(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4: return float("nan")
    ra, rb = ranks(a[ok]), ranks(b[ok])
    if ra.std() == 0 or rb.std() == 0: return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def boot(a, b, n=1000, seed=0):
    rng = np.random.default_rng(seed); a, b = np.asarray(a, float), np.asarray(b, float); out = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a)); out.append(rho(a[i], b[i]))
    out = np.array([o for o in out if np.isfinite(o)])
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))) if len(out) else (float("nan"),) * 2


for r in rows:
    r["breadth_clip"] = float(np.mean([max(h, -1.0) for h in r["H"].values()]))
    r["pays_share"] = float(np.mean(list(r["pays"].values())))
    r["mem"] = float(r["memorised_T"])
    r["neg_E_T"] = -r["E_T"]; r["neg_wnorm"] = -r["wnorm"]
    r["Mx_gain"] = r["Mx"]
WAYS = []
for r in rows:
    if r["way"] not in WAYS: WAYS.append(r["way"])
out = dict(n_rows=len(rows), seeds=sorted({r["seed"] for r in rows}))
md = []

# ---- table of cells (mean over seeds)
COLS = [("E_T", "exposures to learn the target (steps)", "%.0f"), ("E_total", "exposures in all, preparation included", "%.0f"), ("G_T", "held-back accuracy G", "%.2f"),
        ("common_T", "commonest-answer share", "%.2f"), ("mem", "share of runs that memorised", "%.2f"), ("Mx", "world-model excess", "%.2f"),
        ("Z_mean", "head start Z", "%.2f"), ("H_same", "forward help, same skill", "%.2f"), ("H_other", "forward help, other skill", "%.2f"),
        ("breadth", "breadth (mean forward help)", "%.2f"), ("breadth_clip", "breadth, each help floored at -1", "%.2f"),
        ("D", "durability D", "%.2f"), ("R", "relearning saving R", "%.2f"), ("H_T", "help to the target itself", "%.2f"), ("pays_share", "share of new tasks where preparation paid for itself", "%.2f"),
        ("compute", "compute to teach target (multiplications and additions)", "%.2e"), ("n_live", "hidden neurons at the end", "%.1f")]
cells = {}
for s in SETS:
    for w in WAYS:
        rr = [r for r in rows if r["set"] == s and r["way"] == w]
        if not rr: continue
        cells[(s, w)] = {c: float(np.mean([r[c] for r in rr])) for c, _, _ in COLS}
        cells[(s, w)]["n"] = len(rr)
        cells[(s, w)]["sd_breadth"] = float(np.std([r["breadth"] for r in rr]))
out["cells"] = {f"{s}|{w}": v for (s, w), v in cells.items()}
for s in SETS:
    md.append(f"\n### Task set `{s}`: mean over {max(v['n'] for (ss, w), v in cells.items() if ss == s)} random starts\n")
    md.append("| Way of teaching | " + " | ".join(h for _, h, _ in COLS) + " |")
    md.append("|---|" + "---|" * len(COLS))
    for w in WAYS:
        if (s, w) in cells: md.append(f"| {w} | " + " | ".join(f % cells[(s, w)][c] for c, _, f in COLS) + " |")

# ---- the owner's hypothesis: correlations of world-model excess with each outcome
OUT = [("breadth", "breadth"), ("breadth_clip", "breadth floored at -1"), ("H_same", "forward help, same skill"), ("H_other", "forward help, other skill"), ("D", "durability"), ("R", "relearning saving"), ("Z_mean", "head start")]
hyp = {}
md.append("\n### Does a higher world-model excess go with a better quality of learning? Spearman correlation (rank correlation, -1 to 1, 0 = no link)\n")
md.append("Rows: the quantity paired with world-model excess Mx. Columns: inside each task set over every run (way x random start); all four sets pooled; across the way-means (one point per way and set).\n")
md.append("| Paired with Mx | " + " | ".join(f"set {s}" for s in SETS) + " | all runs pooled (95% interval from resampling runs) | across cell means |")
md.append("|---|" + "---|" * (len(SETS) + 2))
for key, lab in OUT:
    per = [rho([r["Mx"] for r in rows if r["set"] == s], [r[key] for r in rows if r["set"] == s]) for s in SETS]
    a, b = [r["Mx"] for r in rows], [r[key] for r in rows]
    lo, hi = boot(a, b)
    cm = rho([v["Mx"] for v in cells.values()], [v[key] for v in cells.values()])
    # within a way: remove the way mean so that only run-to-run differences are left
    hyp[key] = dict(per_set=per, pooled=rho(a, b), ci=[lo, hi], cell_means=cm, n_runs=len(a), n_cells=len(cells))
    md.append(f"| {lab} | " + " | ".join("%.2f" % p for p in per) + f" | {rho(a, b):.2f} ({lo:.2f} to {hi:.2f}), n = {len(a)} | {cm:.2f}, n = {len(cells)} |")
# without the ways that were given the quantity as an answer, and within-way only
rr = [r for r in rows if r["way"] != "aux_true"]
md.append("\nThe same, leaving out the `aux_true` way (the only one asked for the quantity as an output):\n")
md.append("| Paired with Mx | all runs pooled (n = %d) |" % len(rr)); md.append("|---|---|")
for key, lab in OUT[:2] + OUT[4:6]:
    a, b = [r["Mx"] for r in rr], [r[key] for r in rr]; lo, hi = boot(a, b)
    hyp[key]["without_aux"] = dict(rho=rho(a, b), ci=[lo, hi]); md.append(f"| {lab} | {rho(a, b):.2f} ({lo:.2f} to {hi:.2f}) |")
md.append("\nWithin one way (differences between random starts only): mean over cells of the Spearman correlation of Mx with each outcome.\n")
md.append("| Paired with Mx | mean within-cell correlation | cells used |"); md.append("|---|---|---|")
for key, lab in OUT[:2] + OUT[4:6]:
    vals = []
    for (s, w) in cells:
        rr2 = [r for r in rows if r["set"] == s and r["way"] == w]
        v = rho([r["Mx"] for r in rr2], [r[key] for r in rr2])
        if np.isfinite(v): vals.append(v)
    hyp[key]["within_cell_mean"] = float(np.mean(vals)) if vals else None
    md.append(f"| {lab} | {np.mean(vals):.2f} | {len(vals)} |")
out["hypothesis"] = hyp

# ---- early signals
SIG = [("Mx", "world-model excess when the target is learned"), ("M_mid", "world-model excess when half the training questions are right"), ("G_T", "held-back accuracy of the target"),
       ("neg_E_T", "minus exposures to learn the target"), ("PR", "participation ratio of the hidden activity"), ("neg_wnorm", "minus first-layer weight size")]
sig = {}
md.append("\n### Early signals: Spearman correlation of a signal read when the target is learned (before any later task) with the later outcome, inside each task set\n")
md.append("| Signal | with breadth: " + " | ".join(SETS) + " | median of the four | with durability: median of the four | with relearning saving: median of the four |")
md.append("|---|" + "---|" * (len(SETS) + 3))
for key, lab in SIG:
    d = {}
    for oc in ("breadth", "D", "R"):
        d[oc] = [rho([r[key] for r in rows if r["set"] == s and key in r], [r[oc] for r in rows if r["set"] == s and key in r]) for s in SETS]
    sig[key] = d
    md.append(f"| {lab} | " + " | ".join("%.2f" % x for x in d["breadth"]) + f" | {np.nanmedian(d['breadth']):.2f} | {np.nanmedian(d['D']):.2f} | {np.nanmedian(d['R']):.2f} |")
out["signals"] = sig

# ---- EXPLORATORY, post hoc (chosen after reading q02): what else could explain the links
md.append("\n### Post hoc 1: the same correlations among the eight ways that all use 32 hidden neurons (so network size cannot explain them)\n")
F32 = {"fixed_alone", "fixedwd_alone", "scalar_alone", "onehot_alone", "related_first", "together", "aux_true", "control_shuffled_related"}
rr = [r for r in rows if r["way"] in F32]
md.append("| Paired with Mx | inside each set: " + " | ".join(SETS) + " | all these runs pooled |"); md.append("|---|" + "---|" * (len(SETS) + 1))
ph = {}
for key, lab in OUT[:2] + OUT[4:6]:
    per = [rho([r["Mx"] for r in rr if r["set"] == s], [r[key] for r in rr if r["set"] == s]) for s in SETS]
    a, b = [r["Mx"] for r in rr], [r[key] for r in rr]; lo, hi = boot(a, b)
    ph[key] = dict(per_set=per, pooled=rho(a, b), ci=[lo, hi], n=len(rr))
    md.append(f"| {lab} | " + " | ".join("%.2f" % p for p in per) + f" | {rho(a, b):.2f} ({lo:.2f} to {hi:.2f}), n = {len(rr)} |")
out["post_hoc_fixed32"] = ph
md.append("\n### Post hoc 2: what goes with breadth? Spearman correlation of breadth with other measures, inside each task set\n")
md.append("| Paired with breadth | " + " | ".join(SETS) + " | median |"); md.append("|---|" + "---|" * (len(SETS) + 1))
ph2 = {}
for key, lab in [("n_live", "hidden neurons at the end (size of the network)"), ("G_T", "held-back accuracy of the target"), ("Mx", "world-model excess"), ("D", "durability"), ("neg_wnorm", "minus first-layer weight size"), ("E_T", "exposures to learn the target")]:
    per = [rho([r[key] for r in rows if r["set"] == s], [r["breadth"] for r in rows if r["set"] == s]) for s in SETS]
    ph2[key] = per; md.append(f"| {lab} | " + " | ".join("%.2f" % p for p in per) + f" | {np.nanmedian(per):.2f} |")
out["post_hoc_breadth"] = ph2
md.append("\n### Post hoc 3: held-back accuracy G against world-model excess Mx, and against durability (is a rule learned also a model of the world, and is it kept?)\n")
md.append("| Pair | " + " | ".join(SETS) + " |"); md.append("|---|" + "---|" * len(SETS))
for k1, k2, lab in [("Mx", "G_T", "world-model excess with held-back accuracy"), ("G_T", "D", "held-back accuracy with durability"), ("G_T", "breadth", "held-back accuracy with breadth")]:
    per = [rho([r[k1] for r in rows if r["set"] == s], [r[k2] for r in rows if r["set"] == s]) for s in SETS]
    md.append(f"| {lab} | " + " | ".join("%.2f" % p for p in per) + " |")
md.append("\n### The two-arm test (the owner's design): the target task taught after simpler related tasks (arm B) against taught alone (arm A), same network design, paired by random start\n")
md.append("| Task set | Design | Exposures to learn the target: alone (median) | after related tasks (median) | Starts where the target needed fewer exposures after related tasks | Exposures in all, preparation included (median) | Durability alone | Durability after related | Held-back accuracy alone | after related | Relearning saving alone | after related |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
two = {}
for s in SETS:
    for design, a_w, b_w in [("fixed 32", "fixed_alone", "related_first"), ("grown", "grown_alone", "grown_related"), ("fixed 32, control with shuffled related answers", "fixed_alone", "control_shuffled_related")]:
        A = {r["seed"]: r for r in rows if r["set"] == s and r["way"] == a_w}; B = {r["seed"]: r for r in rows if r["set"] == s and r["way"] == b_w}
        sd = sorted(set(A) & set(B))
        if not sd: continue
        f = lambda k, X: float(np.median([X[i][k] for i in sd]))
        fewer = sum(B[i]["E_T"] < A[i]["E_T"] for i in sd)
        two[f"{s}|{design}"] = dict(EA=f("E_T", A), EB=f("E_T", B), fewer=fewer, n=len(sd), Etot=f("E_total", B))
        md.append(f"| {s} | {design} | {f('E_T', A):.0f} | {f('E_T', B):.0f} | {fewer} of {len(sd)} | {f('E_total', B):.0f} | {f('D', A):.2f} | {f('D', B):.2f} | {f('G_T', A):.2f} | {f('G_T', B):.2f} | {f('R', A):.2f} | {f('R', B):.2f} |")
out["two_arm"] = two

md.append("\n### Early signals read inside one way only: mean over the cells (task set x way) of the Spearman correlation across random starts\n")
md.append("| Signal | with breadth | with durability | with relearning saving | cells used |"); md.append("|---|---|---|---|---|")
wc = {}
for key, lab in SIG:
    row = []
    for oc in ("breadth", "D", "R"):
        vals = []
        for (s, w) in cells:
            rr2 = [r for r in rows if r["set"] == s and r["way"] == w and key in r]
            v = rho([r[key] for r in rr2], [r[oc] for r in rr2])
            if np.isfinite(v): vals.append(v)
        row.append((float(np.mean(vals)) if vals else float("nan"), len(vals)))
    wc[key] = row; md.append(f"| {lab} | " + " | ".join("%.2f" % x[0] for x in row) + f" | {row[0][1]} |")
out["signals_within_cell"] = wc
# ---- the arms for protocol.report
arms = {}
for w in WAYS:
    rr = [r for r in rows if r["way"] == w]
    arms[w] = {m: [r[m] for r in rr] for m in ("Mx", "breadth", "H_T", "D", "R", "G_T", "E_T", "E_total")}
arms["all_cells"] = {"rho_Mx_breadth_by_set": hyp["breadth"]["per_set"]}
out["arms_q02"] = arms
out["arms_q03"] = {k: {"abs_rho_breadth": [abs(x) if np.isfinite(x) else 0.0 for x in sig[kk]["breadth"]]} for k, kk in
                   (("Mx", "Mx"), ("M_mid", "M_mid"), ("G", "G_T"), ("E_T", "neg_E_T"), ("PR", "PR"), ("wnorm", "neg_wnorm"))}
json.dump(out, open(os.path.join(HERE, "results", name + "_summary.json"), "w"), indent=1, default=float)
open(os.path.join(HERE, "tables_" + name + ".md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
