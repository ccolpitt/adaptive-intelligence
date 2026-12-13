import json, numpy as np
def med(x):
    x = [v for v in x if v is not None]
    return float(np.median(x)) if x else None
r = json.load(open("sm001_results.json"))["arms"]
print("sm001"); fx = med(r["fixed"]["compute"])
for a, d in r.items():
    print(a, "mastered", np.mean(d["mastered"]), "hidden", d["hidden"][0], "delayed links", d["delayed_links"][0], "steps", med(d["steps"]), "compute %.3g" % (med(d["compute"]) or 0), "ratio to fixed %.2f" % ((med(d["compute"]) or 0) / fx))
r = json.load(open("sm002_results.json"))
print("sm002 best", np.round(r["best_loss_by_position"], 3), "det count", r["determined_share_by_position"], "reach", r["reaching_position"])
for a, d in r["arms"].items():
    print(a, "loss by pos", [round(float(np.mean(d[f"loss_pos{t}"])), 3) for t in range(5)], "det acc", round(float(np.mean(d["det_acc"])), 3), "steps", med(d["steps_to_mastery"]), "compute %.3g" % med(d["compute_at_mastery"]), "gap", round(float(np.mean(d["gap_free"])), 3), "worst det acc", round(float(np.min(d["det_acc"])), 3))
r = json.load(open("sm003_results.json"))["arms"]
print("sm003")
for a, d in r.items():
    print(a, "mastered", np.mean(d["mastered"]), {k: round(float(np.mean(d["heldback_" + k])), 2) for k in ["less", "add", "sub", "next", "max", "all"]}, "median steps", med(d["steps"]), "median compute %.3g" % med(d["compute"]))
    ms = np.array(d["mastered"]) == 1
    print("   add among mastered runs", round(float(np.mean(np.array(d["heldback_add"])[ms])), 2) if ms.any() else None, "n", int(ms.sum()))
