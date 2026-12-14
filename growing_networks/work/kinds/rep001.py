"""Table for kinds001 from results/rows_<tag>.jsonl. Usage: rep001.py [tag] [--write]"""
import sys, os, json, math, statistics as st, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../swarm")))
TASKS = ["sumdiff", "compare", "calc", "B1", "B2", "pointer", "largest4", "shapecolour", "count8"]
KINDS = ["add", "prod", "gate", "mask", "group", "max", "eq", "div", "run"]
tag = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "k001"
rows = [json.loads(l) for l in open(os.path.join(HERE, "results", f"rows_{tag}.jsonl"))]
# only seeds finished for every (task, kind) cell that exists
cells = collections.defaultdict(dict)
for r in rows: cells[(r["task"], r["kind"])][r["seed"]] = r
seedsets = [set(v) for v in cells.values()]
seeds = sorted(set.intersection(*seedsets)) if seedsets else []
# complete seeds: those present in all cells
print("complete seeds:", seeds)

def smallest(vals, frac=0.8):
    n = len(vals)
    for s in [1, 2, 3, 4, 5, 6, 8]:
        if sum(1 for v in vals if v is not None and v <= s) >= math.ceil(frac * n): return s
    return None

tab = {}
for (t, k), d in cells.items():
    rs = [d[s] for s in seeds if s in d]
    vals = [r["min_hidden"] for r in rs]
    n = smallest(vals)
    ok = [r for r in rs if r["min_hidden"] is not None]
    tab[(t, k)] = dict(n=n, learned=len(ok), of=len(rs), held=(st.fmean(r["held"] for r in ok) if ok else None),
                       conns=(st.median(r["conns"] for r in ok) if ok else None), med=(st.median([v if v is not None else 99 for v in vals])),
                       common=rs[0]["base_common"] if rs else None)
if "--md" in sys.argv:
    print("| task | " + " | ".join(KINDS) + " |"); print("|---|" + "---|" * len(KINDS))
    for t in TASKS:
        line = []
        for k in KINDS:
            c = tab.get((t, k))
            if not c: line.append("n/a"); continue
            line.append(f"{c['n'] if c['n'] else '>8'} / {('%.2f' % c['held']) if c['held'] is not None else '-'}")
        print(f"| {t} | " + " | ".join(line) + " |")
    print()
    print("learned of seeds (smallest size is the 80% size, held = mean share of held-back questions right at each seed's own smallest size)")
for t in TASKS:
    print(t, {k: (tab[(t, k)]["n"], tab[(t, k)]["learned"], None if tab[(t, k)]["held"] is None else round(tab[(t, k)]["held"], 2)) for k in KINDS if (t, k) in tab})
if "--write" in sys.argv:
    import protocol
    arms = {}
    for (t, k), d in cells.items():
        rs = [d[s] for s in seeds if s in d]
        arms[f"{t}:{k}"] = dict(min_hidden=[r["min_hidden"] for r in rs], held=[r["held"] for r in rs])
    out = protocol.report("kinds001-each-kind-alone", {"arms": arms}, notes=f"Rows in growing_networks/work/kinds/results/rows_{tag}.jsonl. Seeds finished for every cell: {seeds} (registered 10; time allowed fewer).")
    print(out["verdict"]); print(json.dumps(out["judge"], indent=0)[:3000])
