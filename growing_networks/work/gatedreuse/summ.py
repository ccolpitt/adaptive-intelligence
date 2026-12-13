from report import *
res = results()
for f, a in res["gr005-against-best-fixed-way"]["arms"].items():
    v = a["ratio_to_best_fixed"]; print("gr005", f, "best gated", a["_best_gated"], "best fixed", a["_best_fixed"], "median", round(float(np.median(v)), 2), "range", round(min(v), 2), round(max(v), 2))
for k, v in res["gr001-gates-open-by-family"]["arms"].items(): print("gr001", k, "median share open", round(float(np.median(v["open_share"])), 3))
for k, v in res["gr004-no-single-cost-works"]["arms"].items():
    x = v["worst_family_ratio_s1"]; print("gr004", k, "median worst-family ratio", round(float(np.median(x)), 2), "min", round(min(x), 2), "seeds", len(x))
for fam, (fm, n) in FAMS.items():
    R = rows(fm, n); print(fam, {NAMES.get(k, k): round(float(np.median(ratio(R, k))), 2) for k in FIXED + list(NAMES)})
