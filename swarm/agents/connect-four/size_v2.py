"""How many openings does a 0.05 difference need? From the per-opening results of
variance_probe.py (champion and a near copy of it on 200 openings: 42 two-move and
158 three-move, six solver depths, both seats; each opening's score is the mean of its 12 games).
Rule used: one-sided z = 1.645 (the project's convention, harness/stats.py), power 80% (z = 0.84)."""
import json, math
import numpy as np

b = np.load("out/variance_probe_champion.npy")
n = np.load("out/variance_probe_near.npy")
a = b.mean(axis=(0, 2))
c = n.mean(axis=(0, 2))
two, three = slice(0, 42), slice(42, 200)
Z = 1.645 + 0.84
res = {"per_game_sd": float(b.std()), "per_opening_sd_all": float(a.std(ddof=1)),
       "per_opening_sd_two_move": float(a[two].std(ddof=1)),
       "per_opening_sd_three_move": float(a[three].std(ddof=1)),
       "mean_two_move": float(a[two].mean()), "mean_three_move": float(a[three].mean()),
       "intraclass_correlation": float(a.var(ddof=1) / b.var()),
       "correlation_champion_vs_near_copy": float(np.corrcoef(a, c)[0, 1])}
res["design_effect_12_games_per_opening"] = 1 + 11 * res["intraclass_correlation"]
s2, s3 = res["per_opening_sd_two_move"], res["per_opening_sd_three_move"]


def sd_single(k2, k3):
    """SD of one policy's mean score over a fixed set of k2 two-move and k3 three-move openings."""
    return math.sqrt(k2 * s2 ** 2 + k3 * s3 ** 2) / (k2 + k3)


table = []
for k2, k3, label in ((None, 14, "14 (size of version 1's set; pooled SD)"), (42, 0, "42 two-move"),
                      (42, 42, "84"), (42, 78, "120 (proposed)"), (42, 158, "200")):
    if k2 is None:
        k = 14
        sd1 = res["per_opening_sd_all"] / math.sqrt(k)
    else:
        k = k2 + k3
        sd1 = sd_single(k2, k3)
    row = {"openings": k, "label": label, "games": k * 12, "sd_one_policy": sd1}
    for rho in (0.76, 0.5, 0.24, 0.0):
        row[f"detectable_rho_{rho}"] = Z * sd1 * math.sqrt(2 * (1 - rho))
    table.append(row)
res["table"] = table
res["openings_needed_for_0.05"] = {
    str(r): math.ceil((Z * res["per_opening_sd_all"] * math.sqrt(2 * (1 - r)) / 0.05) ** 2)
    for r in (0.76, 0.5, 0.24, 0.0)}
res["smallest_correlation_for_0.05_at_120"] = 1 - (0.05 * math.sqrt(120) / (Z * res["per_opening_sd_all"])) ** 2 / 2
json.dump(res, open("out/size_v2.json", "w"), indent=1)
print(json.dumps(res, indent=1))
