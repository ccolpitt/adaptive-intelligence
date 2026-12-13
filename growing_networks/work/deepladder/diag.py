"""Task 3: why products do not help the shared side. From final rows (default final_A.jsonl): per shared arm, median total, share of compute in lessons
on old tasks, in tests, in the new task, and the median compute of stages B2, B3, B4 and of everything before them; and the median steps."""
import json, os, sys, statistics as st
H = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(l) for l in open(os.path.join(H, sys.argv[1] if len(sys.argv) > 1 else "final_A.jsonl"))]
for a in sorted({r["arm"] for r in rows if r["arm"].startswith("shared")}):
    R = [r for r in rows if r["arm"] == a]
    tot = st.median(r["work"] for r in R)
    def share(k): return st.median(sum(s[k] for s in r["stages"]) / r["work"] for r in R)
    stg = lambda t, k: st.median(next(s[k] for s in r["stages"] if s["task"] == t) for r in R)
    print("%-14s n=%d total %.3g | share new %.2f lessons %.2f tests %.2f | stage work B2 %.2g B3 %.2g B4 %.2g | lessons work B2 %.2g B3 %.2g B4 %.2g | steps B2 %d B3 %d B4 %d" % (
        a, len(R), tot, share("new"), share("old"), share("test"), stg("B2", "work"), stg("B3", "work"), stg("B4", "work"),
        stg("B2", "old"), stg("B3", "old"), stg("B4", "old"), stg("B2", "steps"), stg("B3", "steps"), stg("B4", "steps")))
alone = {}
for r in rows:
    if r["arm"] in ("sep_add", "sep_any") and r["task"] in ("B2", "B3", "B4"): alone.setdefault((r["arm"], r["task"]), []).append(r)
for (a, t), R in sorted(alone.items()): print(a, t, "alone median work %.3g steps %d" % (st.median(r["work"] for r in R), st.median(r["steps"] for r in R)))
