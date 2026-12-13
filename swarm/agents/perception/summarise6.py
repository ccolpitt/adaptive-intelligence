"""Tables for round six. Usage: python swarm/agents/perception/summarise6.py [OUTDIR]  (default: out6 next to this file)"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "out6"


def rows(name):
    p = D / name
    return [json.loads(l) for l in p.open()] if p.exists() else []


def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return "-"
    return f"{100*np.mean(v):.1f}% (n={len(v)})" if len(v) > 1 else f"{100*v[0]:.1f}% (n=1)"


print("## exp-090: board reader, broad training (whole boards right, 1,000 pictures); round five for comparison")
r5 = [json.loads(l) for l in (Path(__file__).parent / "out" / "exp075.jsonl").open()]
r6 = rows("exp090.jsonl")
conds = []
for r in r6:
    if r["condition"] not in conds:
        conds.append(r["condition"])
print("| Test view | Round five (narrow training, 3 runs) | Broad training, 300 pictures | Broad training, 1,000 pictures |")
print("|---|---|---|---|")
for c in conds:
    a = [r["board"] for r in r5 if r["size"] == 1000 and r["condition"] == c.replace(" (round-five view)", "")]
    b = [r["board"] for r in r6 if r["size"] == 300 and r["condition"] == c]
    d = [r["board"] for r in r6 if r["size"] == 1000 and r["condition"] == c]
    print(f"| {c} | {ms(a)} | {ms(b)} | {ms(d)} |")

print("\n## exp-091: counting (exact count right)")
R = rows("exp091.jsonl")
g = defaultdict(list)
for r in R:
    g[(r["arm"], r["test"])].append(r)
print("| Trained on | Tested on | exact | within 1 | commonest-answer baseline | nearest-trained-count baseline | runs |")
print("|---|---|---|---|---|---|---|")
for (arm, test), v in g.items():
    print(f"| {arm} | {test} | {ms([x['exact'] for x in v])} | {ms([x['within1'] for x in v])} | "
          f"{ms([x['commonest_baseline'] for x in v])} | {ms([x['nearest_trained_baseline'] for x in v])} | {len(v)} |")

print("\n## exp-092: join (accuracy on 2,000 unseen picture pairs)")
R = [r for r in rows("exp092.jsonl")]
for r in R:
    if r["kind"] in ("reader", "baselines on test pairs") or r["kind"].startswith("number head"):
        print(r)
g = defaultdict(list)
for r in R:
    if r["kind"] == "pairs":
        g[(r["n_pairs"], r["arm"])].append(r)
print("| Labelled pairs | Arm | equal | less | add (exact sum) | less on held-back pairs | less on others | add on held-back | add on others | runs |")
print("|---|---|---|---|---|---|---|---|---|---|")
for (n, arm), v in sorted(g.items()):
    f = lambda k: ms([x[k] for x in v])
    print(f"| {n} | {arm} | {f('equal')} | {f('less')} | {f('add')} | {f('less_held')} | {f('less_seen')} | {f('add_held')} | {f('add_seen')} | {len(v)} |")

print("\n## exp-093: overlap of hidden neurons across channels")
R = rows("exp093.jsonl")
g = defaultdict(list)
for r in R:
    g[r["arm"]].append(r)
for arm, v in g.items():
    print(f"\n{arm} ({len(v)} runs); accuracy per channel:", {c: ms([x['accuracy'][c] for x in v]) for c in v[0]['accuracy']})
    print("| Layer | share of neurons firing | retrieval of the number across channels (chance 14%) | retrieval for the number 3 | top-8 sets: overlap same number | different number | chance | firing sets: overlap same | different | next number | neurons in the top-8 of all four channels (chance 0.016) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for ly in ("h1", "h2"):
        f = lambda k: float(np.mean([x["analysis"][ly][k] for x in v]))
        print(f"| {ly.upper()} | {f('share_firing'):.2f} | {f('retrieval'):.2f} | {f('retrieval_for_3'):.2f} | {f('sel_jaccard_same'):.2f} | {f('sel_jaccard_diff'):.2f} | "
              f"{f('sel_jaccard_chance'):.2f} | {f('fire_jaccard_same'):.2f} | {f('fire_jaccard_diff'):.2f} | {f('fire_jaccard_adjacent'):.2f} | {f('sel_in_all_four'):.2f} |")

print("\n## exp-094 part A: pictures needed per rung (accuracy on 2,000 unseen pictures)")
R = rows("exp094.jsonl")
A = [r for r in R if r["part"] == "A"]
g = defaultdict(list)
for r in A:
    g[(r["rung"], r["n"])].append(r["acc"])
rungs = list(dict.fromkeys(r["rung"] for r in A))
ns = sorted({r["n"] for r in A})
print("| Rung | chance (commonest answer) | " + " | ".join(f"{n} pictures" for n in ns) + " |")
print("|---|---|" + "---|" * len(ns))
for ru in rungs:
    ch = [r["chance"] for r in A if r["rung"] == ru][0]
    print(f"| {ru} | {100*ch:.0f}% | " + " | ".join(ms(g[(ru, n)]) for n in ns) + " |")
print("\n## exp-094 part B: counting after rungs (exact, 1,500 unseen pictures, 600 steps)")
B = [r for r in R if r["part"] == "B"]
for r in B:
    if r["kind"] == "rungs taught":
        print("rungs taught", r["seed"], r["arm"], "steps", r["rung_steps"], "final accuracy per rung", [round(a, 3) for a in r["rung_acc"]])
g = defaultdict(list)
for r in B:
    if r["kind"] == "counting":
        g[(r["n"], r["arm"])].append(r["exact"])
print("| Counting pictures | scratch | after real rungs | after shuffled rungs |")
print("|---|---|---|---|")
for n in sorted({k[0] for k in g}):
    print(f"| {n} | " + " | ".join(ms(g[(n, a)]) for a in ("scratch", "real rungs", "shuffled rungs")) + " |")
