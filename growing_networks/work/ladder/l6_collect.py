"""Summarise l6_results.json. Usage: .venv/bin/python growing_networks/work/ladder/l6_collect.py <seeds comma list> <arm> [<arm> ...] [--curve]
For each arm (a climb or shared arm) and the alone control: medians over the seeds of hidden neurons at the end, total training
steps, compute P (and Pc with frozen outputs kept), memory, tasks kept, and the ratio to the alone control (the cheaper of
alone:flat and alone:deep in each run; alone memory and hidden are sums over the 16 networks). --curve prints the break-even
table (per task and running total, median over seeds) for the first arm."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "l6_results.json").read_text())
for _k in list(R):                      # a run redone with the larger step cap replaces the same run under the small cap
    if _k.startswith("climbc:") or _k.startswith("climbnc:"):
        R[_k.replace("climbc:", "climb:", 1).replace("climbnc:", "climbn:", 1)] = R[_k]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
seeds = [int(s) for s in args[0].split(",")]
arms = args[1:]
RUNGS = ["copy", "not", "and", "or", "same", "different", "expr3", "equal", "less", "one_more", "add", "calc", "B1", "B2", "B3", "B4"]


def alone_rows(seed):
    ks = ["alone:flat:ce:20000", "alone:deep:ce:20000"] if f"alone:flat:ce:20000|{seed}" in R else ["alone:flat", "alone:deep"]
    c = [R[f"{k}|{seed}"]["rows"] for k in ks if f"{k}|{seed}" in R]
    if not c:
        return None
    return min(c, key=lambda rows: sum(r["P"] for r in rows))


def tot(rows, k):
    return sum(r[k] for r in rows)


def med(x):
    return float(np.median(x)) if len(x) else float("nan")


def summ(arm):
    out = dict(n=0, hid=[], steps=[], P=[], Pc=[], mem=[], kept=[], rP=[], rPc=[], rmem=[], rcomb=[], mastered=[], cache=[], newn=[])
    for s in seeds:
        k = f"{arm}|{s}"
        if k not in R:
            continue
        rows = R[k]["rows"]
        out["n"] += 1
        out["hid"].append(rows[-1]["hidden"]); out["steps"].append(tot(rows, "steps")); out["P"].append(tot(rows, "P"))
        out["Pc"].append(tot(rows, "Pc")); out["mem"].append(rows[-1]["memory"]); out["kept"].append(16 if rows[-1]["all_kept_at_end"] and all(r["mastered"] for r in rows) else sum(r["mastered"] for r in rows))
        out["mastered"].append(sum(r["mastered"] for r in rows)); out["cache"].append(max(r["cache_numbers"] for r in rows))
        al = alone_rows(s)
        if al:
            aP = tot(al, "P"); amem = tot(al, "memory")
            out["rP"].append(tot(rows, "P") / aP); out["rPc"].append(tot(rows, "Pc") / aP)
            out["rmem"].append(rows[-1]["memory"] / amem)
            out["rcomb"].append(0.6 * tot(rows, "P") / aP + 0.4 * rows[-1]["memory"] / amem)
    return out


print("| arm | runs | hidden at end | steps | compute P (millions) | compute Pc | memory | cache numbers | tasks kept (min) | P / alone | Pc / alone | memory / alone | combined / alone |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for arm in arms + ["alone:flat", "alone:deep", "alone:flat:ce:20000", "alone:deep:ce:20000"]:
    o = summ(arm)
    if o["n"] == 0:
        continue
    if arm.startswith("alone"):
        o["hid"] = [sum(r["hidden"] for r in R[f"{arm}|{s}"]["rows"]) for s in seeds if f"{arm}|{s}" in R]
        o["mem"] = [sum(r["memory"] for r in R[f"{arm}|{s}"]["rows"]) for s in seeds if f"{arm}|{s}" in R]
    f = lambda x, d=2: ("%." + str(d) + "f") % med(x) if x else "-"
    print(f"| {arm} | {o['n']} | {med(o['hid']):.0f} | {med(o['steps']):.0f} | {med(o['P'])/1e6:.0f} | {med(o['Pc'])/1e6:.0f} | {med(o['mem']):.0f} | {med(o['cache']):.0f} | {min(o['kept'])} | {f(o['rP'])} | {f(o['rPc'])} | {f(o['rmem'])} | {f(o['rcomb'])} |")
if "--curve" in sys.argv:
    arm = arms[0]
    print(f"\nBreak-even curve for {arm} (median over runs; alone = cheaper of flat/deep per run)")
    print("| task | climb P this task (M) | alone P this task (M) | per-task ratio | running climb / running alone (P) | running (Pc) | hidden after task |")
    print("|---|---|---|---|---|---|---|")
    for i, t in enumerate(RUNGS):
        pt, at, cr, cc, hh = [], [], [], [], []
        for s in seeds:
            if f"{arm}|{s}" not in R or alone_rows(s) is None:
                continue
            rows, al = R[f"{arm}|{s}"]["rows"], alone_rows(s)
            pt.append(rows[i]["P"]); at.append(al[i]["P"])
            a = sum(r["P"] for r in al[:i + 1])
            cr.append(sum(r["P"] for r in rows[:i + 1]) / a); cc.append(sum(r["Pc"] for r in rows[:i + 1]) / a); hh.append(rows[i]["hidden"])
        print(f"| {t} | {med(pt)/1e6:.2f} | {med(at)/1e6:.2f} | {med([p/a for p,a in zip(pt,at)]):.2f} | {med(cr):.2f} | {med(cc):.2f} | {med(hh):.0f} |")
