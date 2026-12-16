"""analyse_trace.py: how the space grows while the curriculum is taught (rows_main.json, 10 starts): median order score of input numbers 0..7 after k tasks, and vector length d."""
import os, json, sys; sys.dont_write_bytecode = True
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = json.load(open(os.path.join(H, "rows_main.json"))); seeds = sorted({int(k.split(":")[1]) for k in R})
CUR = "copy not and or same different and3 or3 and4 or4 none3 count2 count3 majority3 exactly_two3 count4 n_plus_one plus_two plus_three minus_one minus_two n_equal n_less n_max n_compare n_add n_sub abs_diff n_mul diff_at_least_2 within_one add3 sub3 addsub mul_add max3 rank_of_first".split()
ks = [t[0] for t in R[f"base:{seeds[0]}"]["trace"]]
print("tasks taught so far:", ks); print("last task taught:", [CUR[k - 1] for k in ks])
for a in ["base", "grow_d", "tied", "frozen", "pull"]:
    print(a, "order score of input numbers 0-7:", [round(float(np.median([dict(R[f"{a}:{s}"]["trace"])[k]["order_in"] for s in seeds])), 2) for k in ks])
print("grow_d vector length d (median):", [float(np.median([dict(R[f"grow_d:{s}"]["trace"])[k]["d"] for s in seeds])) for k in ks])
print("base word pair and~or percentile:", [round(float(np.median([dict(R[f"base:{s}"]["trace"])[k]["word_pairs"].get("and~or", np.nan) for s in seeds])), 2) for k in ks])
