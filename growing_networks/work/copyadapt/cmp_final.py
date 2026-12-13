import json, numpy as np
a = json.load(open("cache/rows_main_nested_4.json")); b = json.load(open("cache/rows_final_nested_4.json")); l = json.load(open("cache/rows_less_nested_4.json")); s = json.load(open("cache/rows_relsub_nested_4.json"))
for arm, ref in [("fresh_w", a), ("shared", a), ("frozen", a), ("copy_all", a), ("copy_allmerge", a), ("copy_related", l), ("copy_relsub", s)]:
    x = [b[sd][arm]["compute"] for sd in b]; y = [ref[sd][arm]["compute"] for sd in b]
    same = sum(abs(p - q) < 1e-6 * q for p, q in zip(x, y))
    print(f"{arm:14} registered median {np.median(y):.3e}  final-code median {np.median(x):.3e}  identical on {same}/10 seeds;  all right {sum(b[sd][arm]['all_ok'] for sd in b)}/10")
