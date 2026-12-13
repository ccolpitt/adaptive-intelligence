import json, numpy as np
from itertools import combinations
import sp
ORDER = sp.ORDER; pos = {t: i for i, t in enumerate(ORDER)}
r1 = json.load(open("sp001.json")); by = {}
for r in r1.values(): by.setdefault(r["arm"], []).append(r)
for a, rs in by.items():
    taus = []
    for r in rs:
        o = r["learned_order"]
        if len(o) < 16: continue
        taus.append(sum(1 if pos[x] < pos[y] else -1 for x, y in combinations(o, 2)) / 120)
    print("tau", a, round(float(np.median(taus)), 2), "steps med", np.median([r["steps"] for r in rs]), "slips med", np.median([r["slips"] for r in rs]), "slips range", min(r["slips"] for r in rs), max(r["slips"] for r in rs))
# per-task share of work for sp_base
tw = {}
for r in by["sp_base"]:
    for t, w in r["task_work"].items(): tw[t] = tw.get(t, 0) + w / r["work"] / len(by["sp_base"])
print("share of work sp_base", {t: round(v, 3) for t, v in tw.items()})
# unrelated repay
for n in (4, 8, 16):
    r = json.load(open(f"unrel_eval_{n}.json")).values()
    saved = np.median([v["sep_compute"] - v["work_conn"] for v in r])
    extra = np.median([sum(v["answer_conn"].values()) - sum(v["sep_C"]) for v in r])
    print(n, "teaching saved %.3g" % saved, "answering extra per round of one question per task %.3g" % extra, "rounds to repay", round(saved / extra, 0) if extra > 0 else "never needed")
# ladder
sep = json.load(open("fresh_w_ladder.json")); r5 = json.load(open("sp005.json"))
d = [(v["work_conn"] - sep[str(v["seed"])]["fresh_w"]["compute"], sum(v["answer_conn"].values()) - sum(sep[str(v["seed"])]["fresh_w"]["per_question"].values())) for v in r5.values()]
print("ladder: teaching extra (positive = dearer) median %.3g, answering extra per round %.3g" % (np.median([x for x, _ in d]), np.median([y for _, y in d])))
print("sp_grow ladder H_end", np.median([v["H_end"] for v in r5.values()]), "steps", np.median([v["steps"] for v in r5.values()]), "slips", np.median([v["slips"] for v in r5.values()]), "growths", np.median([v["n_growths"] for v in r5.values()]))
print("ladder sp_grow work median %.3g" % np.median([v["work"] for v in r5.values()]))
print("sp006 park_on steps/H", )
r3 = json.load(open("sp003.json")); print("extras_grow order position of copy_one_more/random_equal", [ (r["learned_order"].index("copy_one_more") if "copy_one_more" in r["learned_order"] else None, r["learned_order"].index("random_equal") if "random_equal" in r["learned_order"] else None) for r in r3.values() if r["arm"]=="extras_grow"][:5])
print("sp003 fixed12 which tasks unlearned (first 3 seeds)", [r["wrong_at_end"] for r in r3.values() if r["arm"]=="extras_fixed12"][:3])
print("sp003 fixed12 visit share on bracket", )
