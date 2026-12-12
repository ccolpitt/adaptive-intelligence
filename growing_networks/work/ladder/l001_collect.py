"""Collect l001 into tables (l001_table.md), l001_results.json and, with `report`, the registered verdict.
Usage: .venv/bin/python growing_networks/work/ladder/l001_collect.py [report]
Works on whatever seeds are finished (every arm of a seed must be present)."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
from lcore import RUNGS  # noqa: E402

done = json.loads((HERE / "l001_partial.json").read_text())
ARMN = ["flat_climb", "flat_scratch", "deep_climb", "deep_scratch"]
MEAS = ["old", "A", "B", "C"]
med = lambda v: float(np.median(v))  # noqa: E731


def seeds_for(rep):
    S = sorted({int(k.split("|")[2]) for k in done if k.split("|")[1] == rep})
    return [s for s in S if all(f"{a}|{rep}|{s}" in done for a in ARMN)]


def rows(arm, rep, s):
    return done[f"{arm}|{rep}|{s}"]["rows"]


def tasks_kept(rs):
    k = 0
    for r in rs:
        if r["mastered"] and r["all_kept"]:
            k += 1
        else:
            break
    return k


def per_task(arm, rep, S, getter):
    return {t: [getter(rows(arm, rep, s)[i]) for s in S] for i, t in enumerate(RUNGS)}


def fmt(x, p=2):
    if x is None:
        return "-"
    if abs(x) >= 1e4 or (0 < abs(x) < 1e-2):
        return f"{x:.2e}"
    return f"{x:.{p}f}".rstrip("0").rstrip(".") if p else f"{x:.0f}"


out_md, results = [], {"arms": {}, "tables": {}}
for rep in ("binary", "onehot"):
    S = seeds_for(rep)
    if not S:
        continue
    n = len(S)
    out_md.append(f"\n## Representation: {rep} ({n} runs with seeds {S[0]}..{S[-1]})\n")
    A = results["arms"]
    for a in ARMN:
        A[f"{a}_{rep}"] = {}
    for a in ("flat_climb", "deep_climb", "flat_scratch", "deep_scratch"):
        d = A[f"{a}_{rep}"]
        d["tasks_kept"] = [tasks_kept(rows(a, rep, s)) if "climb" in a else sum(r["mastered"] for r in rows(a, rep, s)) for s in S]
        d["hidden_total"] = [rows(a, rep, s)[-1]["hidden"] if "climb" in a else sum(r["hidden"] for r in rows(a, rep, s)) for s in S]
        d["memory_total"] = [rows(a, rep, s)[-1]["memory"] if "climb" in a else sum(r["memory"] for r in rows(a, rep, s)) for s in S]
        d["bracket_new_nodes"] = [sum(rows(a, rep, s)[RUNGS.index(t)]["new_nodes"] for t in ("B2", "B3", "B4")) for s in S]
        for t in ("B1", "B2", "B3", "B4"):
            d[f"steps_{t}"] = [rows(a, rep, s)[RUNGS.index(t)]["steps"] for s in S]
            d[f"new_{t}"] = [rows(a, rep, s)[RUNGS.index(t)]["new_nodes"] for s in S]
        for m in ("old", "A", "B", "C"):
            d[f"work_{m}"] = [sum(r["work"][m] for r in rows(a, rep, s)) for s in S]
        d["verify_B"] = [sum(r["verify_B"] for r in rows(a, rep, s)) for s in S]
    fc = A[f"flat_climb_{rep}"]
    fc["depended_add"] = [rows("flat_climb", rep, s)[RUNGS.index("add")]["reuse"]["earlier_depended"] for s in S]
    fc["depended_B1"] = [rows("flat_climb", rep, s)[RUNGS.index("B1")]["reuse"]["earlier_depended"] for s in S]
    for m in MEAS:
        for kind in ("flat", "deep"):
            A.setdefault(f"ratio_{m}_{rep}", {}) if kind == "flat" else None
        A[f"ratio_{m}_{rep}"] = {"ratio": [A[f"flat_climb_{rep}"][f"work_{m}"][i] / A[f"flat_scratch_{rep}"][f"work_{m}"][i] for i in range(n)]}
        A[f"ratio_{m}_deep_{rep}"] = {"ratio": [A[f"deep_climb_{rep}"][f"work_{m}"][i] / A[f"deep_scratch_{rep}"][f"work_{m}"][i] for i in range(n)]}

    # ---------------- table 1: reuse per task (flat climb)
    out_md.append("### 1. How much each task reuses (flat climb: hidden nodes read inputs only). Medians over runs.\n")
    out_md.append("'Earlier nodes read' = hidden nodes built for earlier tasks that the task's answer nodes are connected to. "
                  "'Depended on' = removing that one node (setting its output to zero) makes at least one question wrong "
                  "(ablation effect above zero). 'Share of computation' = of the multiply-adds the task's own answer takes "
                  "(forward, only sources that are not zero), the share spent in earlier-built nodes that are read / depended on. "
                  "'Accuracy with all earlier nodes cut' = share of the task's questions right when every earlier node outputs zero. "
                  "'Attribution agrees' = of the nodes with ablation effect above zero, the share also among the same number of "
                  "highest-attribution earlier nodes.\n")
    out_md.append("| task | hidden nodes then | own new | earlier read | earlier depended on | % of nodes then depended on | % computation in earlier nodes read | % computation in earlier nodes depended on | accuracy, all earlier cut | attribution agrees |")
    out_md.append("|---|---|---|---|---|---|---|---|---|---|")
    tab1 = {}
    for i, t in enumerate(RUNGS):
        g = lambda k: [rows("flat_climb", rep, s)[i]["reuse"][k] for s in S]  # noqa: E731
        ov = [v for v in g("attribution_overlap") if v is not None]
        row = dict(hidden_then=med(g("hidden_then")), own=med(g("own")), read=med(g("earlier_read")), dep=med(g("earlier_depended")),
                   share_nodes=100 * med(g("share_nodes_depended")), comp_read=100 * med(g("share_compute_read")),
                   comp_dep=100 * med(g("share_compute_depended")), acc_cut=med(g("acc_without_all_earlier")),
                   attr=(med(ov) if ov else None))
        tab1[t] = row
        out_md.append(f"| {t} | {fmt(row['hidden_then'],0)} | {fmt(row['own'],0)} | {fmt(row['read'],0)} | {fmt(row['dep'],0)} | {fmt(row['share_nodes'],0)} | {fmt(row['comp_read'],0)} | {fmt(row['comp_dep'],0)} | {fmt(row['acc_cut'])} | {fmt(row['attr'])} |")
    results["tables"][f"reuse_{rep}"] = tab1

    # ---------------- table 2: where the work goes (flat climb), totals
    out_md.append("\n### 2. Where the climb's work goes, and what the 5.7x is (flat rule). Sums over the 16 tasks, median over runs.\n")
    out_md.append("Old = round three's count (every connection, every question). A = a connection costs a multiply-add only "
                  "when its source is not zero, forward plus backward passes, every task's answer nodes computed. "
                  "B = A with only the asked task's answer nodes computed. C = B with earlier nodes the task does not depend on also switched off.\n")
    out_md.append("| measure | climb | 16 networks alone | ratio climb / alone (median of per-run ratios) | 90% range of ratio |")
    out_md.append("|---|---|---|---|---|")
    for m in MEAS:
        r = A[f"ratio_{m}_{rep}"]["ratio"]
        out_md.append(f"| {m} | {fmt(med(fc[f'work_{m}']))} | {fmt(med(A[f'flat_scratch_{rep}'][f'work_{m}']))} | {fmt(med(r))} | {fmt(float(np.percentile(r,5)))} to {fmt(float(np.percentile(r,95)))} |")
    memr = [fc["memory_total"][i] / A[f"flat_scratch_{rep}"]["memory_total"][i] for i in range(n)]
    out_md.append(f"\nMemory (stored numbers): climb {fmt(med(fc['memory_total']),0)}, alone {fmt(med(A[f'flat_scratch_{rep}']['memory_total']),0)}, ratio {fmt(med(memr))}.")
    comb = [0.6 * A[f"ratio_B_{rep}"]["ratio"][i] + 0.4 * memr[i] for i in range(n)]
    out_md.append(f"Combined work against the 16-alone arm (0.6 x compute ratio B + 0.4 x memory ratio): {fmt(med(comb))}.")
    out_md.append(f"Hidden nodes: climb {fmt(med(fc['hidden_total']),0)}, 16 alone {fmt(med(A[f'flat_scratch_{rep}']['hidden_total']),0)}.\n")
    out_md.append("Split of the climb's old-measure work by whose connections they are (median share, %):\n")
    keys = ["own", "head_inputs", "earlier_used", "earlier_unused", "other_heads"]
    for kind, lab in (("split_old", "old"), ("split_new", "A (forward + backward)")):
        shares = {k: [] for k in keys}
        for s in S:
            rs = rows("flat_climb", rep, s)
            tot = sum(sum(r["work"][kind].values()) for r in rs)
            for k in keys:
                shares[k].append(100 * sum(r["work"][kind][k] for r in rs) / tot)
        out_md.append(f"- {lab}: " + ", ".join(f"{k.replace('_',' ')} {fmt(med(shares[k]),1)}" for k in keys))
    shares = {k: [] for k in keys}
    out_md.append("  (own = the task's own new hidden nodes; head inputs = the task's answer nodes reading inputs; earlier used/unused = earlier hidden nodes the task does / does not depend on; other heads = other tasks' answer nodes computed needlessly)")
    out_md.append(f"\nRe-testing every earlier task after each task (not in the totals above, since nothing can change them in the frozen climb), forward only, B-style: median {fmt(med(fc['verify_B']))} multiply-adds, against climb work B {fmt(med(fc['work_B']))}.\n")

    # ---------------- table 3: per task climb vs alone, with break-even
    out_md.append("### 3. Work per task, climb against alone (flat rule, measure B, median over runs), and the break-even\n")
    out_md.append("| task | steps climb | steps alone | new nodes climb | new nodes alone | work B climb | work B alone | per-task ratio | cumulative ratio (old measure) | cumulative ratio (B) | cumulative ratio (C) |")
    out_md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    cum = {m: ([], []) for m in MEAS}
    curve = {}
    for i, t in enumerate(RUNGS):
        gc = lambda arm, f: [f(rows(arm, rep, s)[i]) for s in S]  # noqa: E731
        wb_c, wb_s = med(gc("flat_climb", lambda r: r["work"]["B"])), med(gc("flat_scratch", lambda r: r["work"]["B"]))
        cr = {}
        for m in MEAS:
            c = [sum(rows("flat_climb", rep, s)[j]["work"][m] for j in range(i + 1)) for s in S]
            sc = [sum(rows("flat_scratch", rep, s)[j]["work"][m] for j in range(i + 1)) for s in S]
            cr[m] = med([a / b for a, b in zip(c, sc)])
        curve[t] = dict(work_B_climb=wb_c, work_B_alone=wb_s, cum=cr)
        out_md.append(f"| {t} | {fmt(med(gc('flat_climb', lambda r: r['steps'])),0)} | {fmt(med(gc('flat_scratch', lambda r: r['steps'])),0)} | {fmt(med(gc('flat_climb', lambda r: r['new_nodes'])),0)} | {fmt(med(gc('flat_scratch', lambda r: r['new_nodes'])),0)} | {fmt(wb_c)} | {fmt(wb_s)} | {fmt(wb_c / wb_s if wb_s else None)} | {fmt(cr['old'])} | {fmt(cr['B'])} | {fmt(cr['C'])} |")
    results["tables"][f"curve_{rep}"] = curve
    be = {m: next((t for t in RUNGS if curve[t]["cum"][m] <= 1.0 and t not in ("copy", "not")), None) for m in MEAS}
    out_md.append(f"\nFirst task (after the first two) where the cumulative climb work is at or below the cumulative work of learning alone: {be}. Per-task break-even (B): tasks where climb work per task is below alone: {[t for t in RUNGS if curve[t]['work_B_climb'] < curve[t]['work_B_alone']]}.\n")
    results["tables"][f"breakeven_{rep}"] = be

    # ---------------- table 4: deep vs flat
    out_md.append("### 4. Letting a new hidden node read earlier hidden nodes (deep) against inputs only (flat). Medians over runs.\n")
    out_md.append("| task | new nodes flat climb | new nodes deep climb | new nodes flat alone | new nodes deep alone | steps flat climb | steps deep climb | steps flat alone | steps deep alone |")
    out_md.append("|---|---|---|---|---|---|---|---|---|")
    for t in ("equal", "one_more", "add", "calc", "B1", "B2", "B3", "B4"):
        i = RUNGS.index(t)
        gg = lambda arm, k: fmt(med([rows(arm, rep, s)[i][k] for s in S]), 0)  # noqa: E731
        out_md.append(f"| {t} | {gg('flat_climb','new_nodes')} | {gg('deep_climb','new_nodes')} | {gg('flat_scratch','new_nodes')} | {gg('deep_scratch','new_nodes')} | {gg('flat_climb','steps')} | {gg('deep_climb','steps')} | {gg('flat_scratch','steps')} | {gg('deep_scratch','steps')} |")
    dc = A[f"deep_climb_{rep}"]
    out_md.append("")
    for lab, arm in (("flat climb", fc), ("deep climb", dc), ("flat alone", A[f'flat_scratch_{rep}']), ("deep alone", A[f'deep_scratch_{rep}'])):
        out_md.append(f"- {lab}: tasks kept {fmt(min(arm['tasks_kept']),0)} (min of {n} runs); hidden nodes {fmt(med(arm['hidden_total']),0)}; bracket-task new nodes (B2+B3+B4) {fmt(med(arm['bracket_new_nodes']),0)}; memory {fmt(med(arm['memory_total']),0)}; work old/A/B/C {fmt(med(arm['work_old']))} / {fmt(med(arm['work_A']))} / {fmt(med(arm['work_B']))} / {fmt(med(arm['work_C']))}")
    out_md.append(f"- Climb/alone ratio with the deep rule (old / A / B / C): " + " / ".join(fmt(med(A[f"ratio_{m}_deep_{rep}"]["ratio"])) for m in MEAS))
    out_md.append(f"- Reuse in the deep climb, earlier nodes depended on (median): " + ", ".join(f"{t} {fmt(med([rows('deep_climb', rep, s)[RUNGS.index(t)]['reuse']['earlier_depended'] for s in S]),0)}" for t in ("add", "calc", "B1", "B2", "B3", "B4")))
    out_md.append(f"- Reuse in the flat climb, earlier nodes depended on (median): " + ", ".join(f"{t} {fmt(med([rows('flat_climb', rep, s)[RUNGS.index(t)]['reuse']['earlier_depended'] for s in S]),0)}" for t in ("add", "calc", "B1", "B2", "B3", "B4")))

text = "\n".join(out_md)
(HERE / "l001_table.md").write_text(text)
json.dump(results, open(HERE / "l001_results.json", "w"))
print(text)
if len(sys.argv) > 1 and sys.argv[1] == "report":
    from swarm import protocol
    import l001_run
    r2 = {"arms": {k: v for k, v in results["arms"].items() if k.endswith("_binary")}}
    judged = protocol.judge(l001_run.prediction("binary"), r2)
    print("verdict", judged["verdict"], json.dumps(judged)[:3000])
    protocol.report(l001_run.EXPERIMENT_ID, r2, notes="binary arm judged; onehot in l001_results.json and l001_table.md. Table: growing_networks/work/ladder/l001_table.md")
