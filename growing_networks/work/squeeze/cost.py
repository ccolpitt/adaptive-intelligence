import json, numpy as np
r8 = json.load(open("results/sq008_results.json")); r9 = json.load(open("results/sq009_results.json")); r4 = json.load(open("results/sq004_results.json")); r7 = json.load(open("results/sq007_results.json")); r1 = json.load(open("results/sq001_results.json"))
def med(res, arm, key):
    v = [x[key] for k, x in res.items() if k.split("|")[1] == arm and x["fit"] and x.get(key) is not None]
    return float(np.median(v)) if v else None
print("grow wd0.01 sumdiff total steps (median, sq008):", med(r8, "grow_wd0.01", "total_steps"), "hidden", med(r8, "grow_wd0.01", "hidden"))
for w in (100, 200, 500, 1000, 2000):
    print("sq009 window", w, "total steps", med(r9, f"grow_w{w}", "total_steps"), "hidden", med(r9, f"grow_w{w}", "hidden"), "work", med(r9, f"grow_w{w}", "work"))
print("plain h20 steps to fit", med(r1, "add_plain_h20", "steps"), "wd h4", med(r1, "add_wd_h4", "steps"))
print("sq007 h20 wd0.01 steps to fit", med(r7, "h20_wd0.01", "steps"))
