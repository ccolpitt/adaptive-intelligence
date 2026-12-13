"""Aggregate rows into tables and (with --register) write the protocol results. Usage: report.py [tag] [--write exp1 exp2 ...]"""
import sys, os, json, statistics as st, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../swarm")))
TASKS = ["sumdiff", "compare", "calc", "pointer", "shapecolour"]

def load(path):
    return [json.loads(l) for l in open(path)]

def kinds(p):  # 'ap2p2' -> sorted multiset string of kinds (layer 2 marked with ')
    out, i = [], 0
    while i < len(p):
        c = p[i]; i += 1
        if i < len(p) and p[i] == "2": c += "'"; i += 1
        out.append(c)
    return "".join(sorted(out))

def build(rows):
    arms = {}
    for r in rows:
        key = f"{r['task']}:{r['arm']}" if "arm" in r and r["task"] != "B3" else r["arm"]
        a = arms.setdefault(key, collections.defaultdict(list))
        a["held_f"].append(r["held"] if r["fit"] else 0.0)
        for m in ("fit", "has_group", "has_prod", "has_gate", "hidden", "conns", "work", "n_layer2", "steps", "trials", "slice", "held"):
            a[m].append(r[m])
        a["parts"].append(r["parts"]); a["base_common"].append(r.get("base_common")); a["base_near"].append(r.get("base_near"))
        a["gate_open"].append(r.get("gate_open"))
    return arms

def table(arms, tasks, armnames):
    lines = ["| task | arm | learned of 10 | parts chosen (count of runs) | hidden (median) | conns (median) | billed work (median) | held-back, learned runs (mean) | held-back, all runs (failure = 0, mean) |", "|---|---|---|---|---|---|---|---|---|"]
    for t in tasks:
        for an in armnames:
            a = arms.get(f"{t}:{an}")
            if not a: continue
            n = len(a["fit"]); f = sum(a["fit"])
            c = collections.Counter(kinds(p) for p in a["parts"]).most_common(4)
            hl = [h for h, ok in zip(a["held"], a["fit"]) if ok]
            lines.append(f"| {t} | {an} | {f}/{n} | " + ", ".join(f"{k}:{v}" for k, v in c) + f" | {st.median(a['hidden']):.0f} | {st.median(a['conns']):.0f} | {st.median(a['work']):.2e} | " + (f"{st.fmean(hl):.2f}" if hl else "-") + f" | {st.fmean(a['held_f']):.2f} |")
    return "\n".join(lines)

if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "main"
    arms = build(load(os.path.join(HERE, "results", f"rows_{tag}.jsonl")))
    names = ["full_work", "full_work_q", "full_slice", "full_work_10", "full_slice_10", "full_work_05", "full_slice_05", "person", "person_q", "addonly"]
    print(table(arms, TASKS, names))
    for t in TASKS:
        a = arms.get(f"{t}:full_work")
        if a: print(t, "commonest", round(st.fmean(a["base_common"]), 2), "nearest", round(st.fmean(a["base_near"]), 2))
    if "--write" in sys.argv:
        import protocol
        for e in sys.argv[sys.argv.index("--write") + 1:]:
            want = {"parts001-one-rule-five-tasks": ["full_work", "full_work_q", "full_slice", "person", "person_q", "addonly"],
                    "parts002-slice-size": ["full_work_q", "full_slice", "full_work_10", "full_slice_10", "full_work_05", "full_slice_05"]}[e]
            res = {"arms": {k: {m: [x for x in v] for m, v in a.items() if m in ("held_f", "has_group", "has_prod", "has_gate", "fit", "hidden", "conns", "work")}
                            for k, a in arms.items() if k.split(":")[1] in want}}
            out = protocol.report(e, res, notes="Rows in growing_networks/work/parts/results/rows_main.jsonl.")
            print(e, out["verdict"]); print(json.dumps(out["judge"], indent=0)[:4000])
