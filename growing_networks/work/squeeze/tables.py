"""Tables for the handoff from the registered result files (read only). Usage: python tables.py"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")


def load(e):
    p = os.path.join(R, f"{e}_results.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def cell(res, task, arm):
    rs = [v for k, v in res.items() if k.startswith(f"{task}|{arm}|")]
    n = len(rs)
    fit = [r for r in rs if r["fit"]]
    held = [r["held"] for r in fit]
    return dict(n=n, fit=len(fit), held=float(np.mean(held)) if held else None, sd=float(np.std(held)) if held else None,
                held_all=float(np.mean([r["held"] if r["fit"] else 0 for r in rs])),
                work=float(np.median([r["work"] for r in fit])) if fit else None,
                stored=float(np.median([r["stored"] for r in fit])) if fit else None,
                steps=float(np.median([r["steps"] for r in fit if r.get("steps")])) if fit and all(r.get("steps") for r in fit) else None,
                base={b: float(np.mean([r["baselines"][b] for r in rs])) for b in rs[0]["baselines"]} if rs else {})


def f(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"


def size_table(exp="sq001"):
    res = load(exp)
    out = []
    for task in ("sumdiff", "compare", "calc", "pointer"):
        arms = sorted({k.split("|")[1] for k in res if k.startswith(task + "|")}, key=lambda a: (a.split("_")[0], a.split("_")[1], int(a.split("_h")[1])))
        bl = cell(res, task, arms[0])["base"] if arms else {}
        out.append(f"\n### {task}  (baselines, mean over seeds: " + ", ".join(f"{k.replace('base_', '')} {v:.2f}" for k, v in bl.items()) + ")")
        out.append("| neurons | method | fitted (of 10) | held-back, fitted runs (mean) | held-back, unfitted counted 0 | median work | median steps |")
        out.append("|---|---|---|---|---|---|---|")
        for a in arms:
            c = cell(res, task, a)
            kind, m, h = a.split("_")
            out.append(f"| {h[1:]} | {kind} {m} | {c['fit']} | {f(c['held'])} | {f(c['held_all'])} | {f(c['work'], 0)} | {f(c['steps'], 0)} |")
    return "\n".join(out)


def generic(exp):
    res = load(exp)
    out = []
    for task in ("sumdiff", "compare", "calc", "pointer"):
        arms = []
        for k in res:
            if k.startswith(task + "|"):
                a = k.split("|")[1]
                if a not in arms: arms.append(a)
        if not arms: continue
        out.append(f"\n### {task}")
        out.append("| arm | fitted | held-back (fitted, mean) | held-back, unfitted 0 | median work | median stored |")
        out.append("|---|---|---|---|---|---|")
        for a in arms:
            c = cell(res, task, a)
            out.append(f"| {a} | {c['fit']}/{c['n']} | {f(c['held'])} | {f(c['held_all'])} | {f(c['work'], 0)} | {f(c['stored'], 0)} |")
        bl = cell(res, task, arms[0])["base"]
        out.append("baselines: " + ", ".join(f"{k.replace('base_', '')} {v:.2f}" for k, v in bl.items()))
    return "\n".join(out)


def long_table(exp="sq004"):
    res = load(exp); out = ["| arm | fitted | steps to fit (median) | held at fit | +1000 | +3000 | +10000 | held-back at +10000, best seed |", "|---|---|---|---|---|---|---|---|"]
    if exp == "sq007": out = ["| arm | fitted | steps to fit (median) | held at fit | +3000 | +10000 | +40000 | best seed at +40000 |", "|---|---|---|---|---|---|---|---|"]
    arms = []
    for k in res:
        a = k.split("|")[1]
        if a not in arms: arms.append(a)
    for a in arms:
        rs = [v for k, v in res.items() if k.split("|")[1] == a and v["fit"]]
        n = len([1 for k in res if k.split("|")[1] == a])
        if not rs: out.append(f"| {a} | 0/{n} | - | - | - | - | - | - |"); continue
        g = lambda key: float(np.mean([r["rec"][key] for r in rs]))
        if exp == "sq007":
            out.append(f"| {a} | {len(rs)}/{n} | {np.median([r['steps'] for r in rs]):.0f} | {g('0'):.3f} | {g('3000'):.3f} | {g('10000'):.3f} | {g('40000'):.3f} | {max(r['rec']['40000'] for r in rs):.2f} |"); continue
        out.append(f"| {a} | {len(rs)}/{n} | {np.median([r['steps'] for r in rs]):.0f} | {g('0'):.3f} | {g('1000'):.3f} | {g('3000'):.3f} | {g('10000'):.3f} | {max(r['rec']['10000'] for r in rs):.2f} |")
    return "\n".join(out)


if __name__ == "__main__":
    which = sys.argv[1:] or ["sq001", "sq002", "sq003", "sq004", "sq005", "sq006"]
    for e in which:
        print(f"\n## {e}")
        if e == "sq001": print(size_table(e))
        elif e in ("sq004", "sq007"): print(long_table(e))
        else: print(generic(e))
