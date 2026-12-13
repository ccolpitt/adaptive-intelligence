import json, numpy as np
r = json.load(open("cache/rows_main_nested_4.json")); l = json.load(open("cache/rows_less_nested_4.json")); s = json.load(open("cache/rows_relsub_nested_4.json")); h = json.load(open("cache/rows_hf_nested_4.json"))
def b3(x): return [q["steps"] for q in x["stages"] if q["task"] == "B3"][0]
for lab, src, arm in [("fresh_w", r, "fresh_w"), ("open", r, "shared"), ("frozen", r, "frozen"), ("copy_all", r, "copy_all"), ("copy_related", l, "copy_related"), ("relsub", s, "copy_relsub"), ("relsub_hf", h, "copy_relsub_hf")]:
    v = [b3(src[sd][arm]) for sd in src]; rt = [src[sd][arm]["compute"] / r[sd]["fresh_w"]["compute"] for sd in src]
    print(f"{lab:14} B3 steps min {min(v)} med {np.median(v):.0f} max {max(v)};  x separate min {min(rt):.2f} med {np.median(rt):.2f} max {max(rt):.2f}")
