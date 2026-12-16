import json, numpy as np
R = json.load(open("f001_rows.json")); res = json.load(open("f001_results.json"))
ks = ["all_right","steps","exposures_median","open_mean","loop_cost","batch_cost","single_cost","sep_loop","ratio_loop","ratio_batch","ratio_single","memory_ratio","learn_ratio_final","learn_ratio_search","sec_ratio","sec_shared","sec_separate"]
for arm in ("H128","Hgrow"):
    print(arm)
    for K in (2,4,8,16,32,64):
        s=[r for r in R if r["arm"]==arm and r["K"]==K]
        print(K, " ".join(f"{k}={np.median([r[k] for r in s if r[k] is not None]):.4g}" for k in ks))
for k,v in res["arms"].items():
    if k.startswith("fit"): print(k, np.round(v["sse_ratio"],2), "median", np.median(v["sse_ratio"]))
for arm in ("H128","Hgrow"):
    for kind in ("batch_cost","single_cost","loop_cost"):
        f=res["arms"][f"fit_{arm}_{kind}"]["fits"][0]
        print(arm,kind,"seed0 lin",f["linear"],"log",f["log"])
