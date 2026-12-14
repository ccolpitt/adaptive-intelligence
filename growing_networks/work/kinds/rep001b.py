"""Capacity view from kinds001: per task and kind, median connections per answer of the fixed network at each seed's smallest size (kinds that learned on >= 4 of 5 seeds).
Which sets of kinds come within 1.25x of the best of all nine kinds on every task?"""
import json, os, statistics as st, itertools
HERE = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(l) for l in open(os.path.join(HERE, "results", "rows_k001.jsonl"))]
rows = [r for r in rows if r["seed"] <= 9104]
TASKS = ["sumdiff", "compare", "calc", "B1", "B2", "pointer", "largest4", "shapecolour", "count8"]
KINDS = ["add", "prod", "gate", "mask", "group", "max", "eq", "div", "run"]
c = {}
for t in TASKS:
    for k in KINDS:
        rs = [r for r in rows if r["task"] == t and r["kind"] == k]
        ok = [r for r in rs if r["min_hidden"] is not None]
        if rs and len(ok) >= 4:
            c[(t, k)] = (st.median(r["conns"] for r in ok), st.fmean(r["held"] for r in ok))
print("| task | " + " | ".join(KINDS) + " |"); print("|---|" + "---|" * 9)
for t in TASKS:
    print(f"| {t} | " + " | ".join((f"{c[(t,k)][0]:.0f}" if (t, k) in c else "-") for k in KINDS) + " |")
best = {t: min(c[(t, k)][0] for k in KINDS if (t, k) in c) for t in TASKS}
print("best", best)
def covers(S):
    return [t for t in TASKS if any((t, k) in c and c[(t, k)][0] <= 1.25 * best[t] for k in S)]
others = [k for k in KINDS if k != "add"]
res = []
for n in range(0, 5):
    for comb in itertools.combinations(others, n):
        S = ["add"] + list(comb); cv = covers(S)
        res.append((len(cv), -n, S, cv))
full = [r for r in res if r[0] == 9]
print("smallest sets (adding plus n others) covering all 9 tasks within 1.25x connections:")
for n in range(0, 5):
    sets = [r[2] for r in full if len(r[2]) - 1 == n]
    print(n, sets[:12])
    if sets: break
for k in others:
    S = [x for x in KINDS if x != k]; cv = covers(S)
    print("all except", k, "covers", len(cv), "missing", [t for t in TASKS if t not in cv])
S4 = ["add", "prod", "group", "max"]; print("add,prod,group,max covers", len(covers(S4)), "missing", [t for t in TASKS if t not in covers(S4)])
