"""signal.py: early signals read when the target is first learned (before any later task) against held-back accuracy and kind.
Usage: signal.py DISCOVERY_NAMES(comma) TEST_NAME. Threshold rules are fit on the discovery runs only and scored on the test runs."""
import sys, os, json, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
def load(names):
    rows = []
    for n in names.split(","): rows += [json.loads(l) for l in open(os.path.join(HERE, "results", n + ".jsonl"))]
    return [r for r in rows if r["learned"]]
def rank(x): return np.argsort(np.argsort(x)).astype(float)
def sp(a, b):
    if len(a) < 4 or np.std(a) == 0 or np.std(b) == 0: return float("nan")
    return float(np.corrcoef(rank(a), rank(b))[0, 1])
SIG = {"first-layer weight size": lambda r: -r["wnorm"], "weight size per live neuron": lambda r: -r["wnorm_per_neuron"], "number of live neurons": lambda r: -r["n_live"],
       "participation ratio": lambda r: r["pr"], "margin of right answer": lambda r: r["margin"], "training loss": lambda r: -r["ce_train"], "exposures to learn": lambda r: -np.log(r["E"] + r["E_prep"] + 1)}
dis, tst = load(sys.argv[1]), load(sys.argv[2])
out = []
def table(rows, label):
    g = [r["G"] - r["c"] for r in rows]; d = [r["D"] - r["d"] for r in rows]
    out.append(f"**{label}** ({len(rows)} learned runs)\n\n| signal (sign chosen so that a higher value should mean a better run) | rank correlation with held-back accuracy above commonest, all runs pooled | median over (rule, task) cells of the same, inside one rule and task | rank correlation with durability above commonest, all runs pooled | same, no-practice rules without lock/range (r01 to r17, r20, r23 to r26) |\n|---|---|---|---|---|")
    cells = collections.defaultdict(list)
    for r in rows: cells[(r["rule"], r["target"])].append(r)
    res = {}
    for name, f in SIG.items():
        s = [f(r) for r in rows]
        within = [sp([f(r) for r in c], [r["G"] - r["c"] for r in c]) for c in cells.values() if len(c) >= 6]
        within = [w for w in within if w == w]
        base = [r for r in rows if r["rule"] <= "r26" and not r["practice"]]
        out.append(f"| {name} | {sp(s, g):.2f} | {np.median(within) if within else float('nan'):.2f} (median absolute {np.median(np.abs(within)) if within else float('nan'):.2f}) | {sp(s, d):.2f} | {sp([f(r) for r in base], [r['D']-r['d'] for r in base]):.2f} |")
        res[name] = (sp(s, g), float(np.median(np.abs(within))) if within else float('nan'))
    out.append("")
    return res
rd = table(dis, "Discovery runs (" + sys.argv[1] + ")")
rt = table(tst, "New starts (" + sys.argv[2] + ")")
# threshold rule: best single signal and cut that predicts 'rule learned' (G - c >= 0.25), fit on discovery, scored on test
y = np.array([r["G"] - r["c"] >= 0.25 for r in dis]); yt = np.array([r["G"] - r["c"] >= 0.25 for r in tst])
out.append("**Threshold rule for 'rule learned' (held-back accuracy at least 0.25 above the commonest answer)**: the cut is chosen on the discovery runs (best accuracy), then scored on the new starts. Base rate: share of runs of that kind.\n\n| signal | cut | accuracy on discovery runs | accuracy on new starts | always-guess-commonest accuracy on new starts |\n|---|---|---|---|---|")
for name, f in SIG.items():
    s = np.array([f(r) for r in dis]); st = np.array([f(r) for r in tst])
    best = max(((np.mean((s >= c) == y), c) for c in np.unique(s)), key=lambda t: t[0])
    best2 = max(((np.mean((s < c) == y), c) for c in np.unique(s)), key=lambda t: t[0])
    sgn = ">=" if best[0] >= best2[0] else "<"
    b = best if sgn == ">=" else best2
    pred = (st >= b[1]) if sgn == ">=" else (st < b[1])
    out.append(f"| {name} | {sgn} {b[1]:.3g} | {b[0]:.2f} | {np.mean(pred == yt):.2f} | {max(yt.mean(), 1 - yt.mean()):.2f} |")
print("\n".join(out)); open(os.path.join(HERE, "tables_signal.md"), "w").write("\n".join(out) + "\n")
json.dump({"discovery": rd, "test": rt}, open(os.path.join(HERE, "results", "signal_summary.json"), "w"))
