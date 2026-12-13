"""Print the tables behind the handoff from the result files.

    .venv/bin/python -m perception.summarise DIR
"""
import collections
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])


def rows(name):
    p = d / name
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


print("== exp-071: pictures needed (mean over runs)")
g = collections.defaultdict(list)
for r in rows("exp071.jsonl"):
    g[r["size"]].append(r)
for s in sorted(g):
    print(f"{s:6d} pictures, {len(g[s])} runs: cells {mean(r['test_cell'] for r in g[s]):.4f}  boards {mean(r['test_board'] for r in g[s]):.3f}"
          f"  champion behind it {mean(r['pair_score'] for r in g[s]):.3f}  (min {min(r['pair_score'] for r in g[s]):.3f})")

print("== exp-072: views (mean over 3 runs): cells / whole boards / champion score")
g = collections.defaultdict(list)
for r in rows("exp072.jsonl"):
    g[(r["condition"], r["reader"])].append(r)
conds = list(dict.fromkeys(k[0] for k in g))
for c in conds:
    line = f"{c:45s}"
    for rd in ("narrow", "broad"):
        rs = g.get((c, rd), [])
        if rs:
            ps = [r["pair_score"] for r in rs if "pair_score" in r]
            line += f" | {rd}: {mean(r['cell'] for r in rs):.3f} {mean(r['board'] for r in rs):.3f} {('%.3f' % mean(ps)) if ps else '  -  '}"
    print(line)

print("== exp-073: direct route")
for r in rows("exp073.jsonl"):
    print(f"{r['size']:6d} pictures: same column as champion {r['agree_with_champion']:.3f}  value error {r['value_abs_error']:.3f}  score {r['pair_score']:.3f}")

print("== exp-074: rungs first (mean over runs)")
g = collections.defaultdict(list)
for r in rows("exp074.jsonl"):
    g[(r["size"], r["arm"])].append(r)
for k in sorted(g):
    rs = g[k]
    print(f"{k[0]:3d} pictures, {k[1]:8s}, {len(rs)} runs: cells {mean(r['test_cell'] for r in rs):.4f} boards {mean(r['test_board'] for r in rs):.3f}"
          f"  rung accuracy edge {mean(r['rung_accuracy_edge'] for r in rs):.3f} disc {mean(r['rung_accuracy_disc'] for r in rs):.3f}")
