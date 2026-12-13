import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R = [json.loads(l) for l in open(os.path.join(HERE, "ms_extra_rows.jsonl"))] + [json.loads(l) for l in open(os.path.join(HERE, "ms_final_rows.jsonl"))]
by = {}
for r in R: by.setdefault(r["arm"], {})[r["seed"]] = r
seeds = list(range(200, 210)); med = np.median
sepC = med([sum(by[f"sepC|{n}"][s]["compute"] for n in ["B1", "B2", "B3", "B4"]) for s in seeds])
main = by["shared_sequence"]
for arm in ["shared_sequence", "lazy", "lazy_old1", "lazy_test25", "old1", "test25", "lazy_lrx2"]:
    d = by[arm]; c = np.array([d[s]["compute"] for s in seeds]); ok = sum(d[s]["all_ok"] for s in seeds)
    paired = np.array([d[s]["compute"] / main[s]["compute"] for s in seeds])
    st = [[x["steps"] for x in d[s]["stages"]] for s in seeds if len(d[s]["stages"]) == 4]
    oldshare = med([sum(x["train_old"] for x in d[s]["stages"]) / d[s]["compute"] for s in seeds])
    testshare = med([sum(x["test"] for x in d[s]["stages"]) / d[s]["compute"] for s in seeds])
    print(f"{arm:16s} right {ok}/10 compute median {med(c):.3e} range {c.min():.2e}-{c.max():.2e} ratio vs separate {med(c)/sepC:.2f} ({c.min()/sepC:.2f}-{c.max()/sepC:.2f}) "
          f"vs main (paired median) {med(paired):.2f} steps/stage {np.median(st, axis=0) if st else None} old-lesson share {oldshare:.2f} test share {testshare:.3f}")
print("main steps/stage", np.median([[x["steps"] for x in main[s]["stages"]] for s in seeds], axis=0))
for arm in ["warm_shuffled", "warm_real"]:
    d = by[arm]
    print(arm, "B4 steps median", med([d[s]["steps"] for s in seeds]), "ok", sum(d[s]["ok"] for s in seeds), "B4 compute", f"{med([d[s]['compute'] for s in seeds]):.2e}",
          "pretrain steps", med([d[s]["pre_steps"] for s in seeds]), "pre ok", sum(d[s]["pre_ok"] for s in seeds), "pre compute", f"{med([d[s]['pre_compute'] for s in seeds]):.2e}")
d = by["alone_sharedsize|B4"]
print("alone at size 44 B4 steps median", med([d[s]["steps"] for s in seeds]), "compute", f"{med([d[s]['compute'] for s in seeds]):.2e}")
print("shared_sequence B4 stage steps", med([main[s]["stages"][3]["steps"] for s in seeds]))
