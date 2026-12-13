"""verify.py SEED[,SEED...]   (copyadapt, round nine): the headline claims on seeds you choose, about 45 seconds a seed on one core.
Writes only cache/rows_verify_nested_4.json (never the registered rows). Prints, for B1..B4 on your seeds, steps per stage, compute against separate
networks and memory against separate networks for: separate (fresh_w), open weights, frozen reading, copy all, copy only the related neurons (and read
the whole related network), copy only the related neurons and read only those. Then the claims, and whether each held.
Claims (from cp001, cp004, cp006): (1) copy_all B3 steps are 1.5 to 3 times open weights' and under 0.5 of separate's;
(2) copy_all compute is at least 3 times separate networks' and more than open weights'; (3) copy_all memory is at least 3 times separate;
(4) copy_relsub memory is under 1.6 times separate, compute under 3 times; (5) every arm gets every task right."""
import sys, json
from crun import *

HP = {"all": {"lr_copy": 0.01, "lr_fresh_copy": 0.01, "n0_copy": 16, "window_copy": 1}, "frozen": {"lr_copy": 0.03, "lr_fresh_copy": 0.03}, "copy_related": {"frac": 0.5}, "copy_relsub": {"frac": 0.5}}
ARMS = ["fresh_w", "shared", "frozen", "copy_all", "copy_related", "copy_relsub"]
if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1].split(",")]
    f = CACHE / "rows_verify_nested_4.json"; rows = jload(f); state = {"shared_cfg": json.load(open(UC / "sh_a_brackets_4_easy_hard.json"))}
    tasks = fam2("nested", 4)
    for sd in seeds:
        cur = rows.get(str(sd), {})
        for a in ARMS:
            if a not in cur: cur[a] = run_arm(a, "nested", 4, tasks, sd, HP, state)
        rows[str(sd)] = cur; jsave(f, rows); print("seed", sd, "done", flush=True)
    sel = [rows[str(s)] for s in seeds]; med = lambda v: sorted(v)[len(v) // 2] if len(v) % 2 else (sorted(v)[len(v) // 2 - 1] + sorted(v)[len(v) // 2]) / 2
    steps = lambda a, nm: med([[x["steps"] for x in r[a]["stages"] if x["task"] == nm][0] for r in sel])
    print(f"{'arm':14}{'right':>7}{'B2':>6}{'B3':>6}{'B4':>6}{'x separate':>12}{'memory x sep':>14}")
    S = {}
    for a in ARMS:
        S[a] = dict(right=sum(r[a]["all_ok"] for r in sel), b3=steps(a, "B3"), ratio=med([r[a]["compute"] / r["fresh_w"]["compute"] for r in sel]), mem=med([r[a]["memory"] / r["fresh_w"]["memory"] for r in sel]))
        print(f"{a:14}{S[a]['right']:>4}/{len(sel):<2}{steps(a, 'B2'):>6.0f}{S[a]['b3']:>6.0f}{steps(a, 'B4'):>6.0f}{S[a]['ratio']:>12.2f}{S[a]['mem']:>14.2f}")
    claims = {"1 copy_all B3 steps 1.5-3x open, under 0.5 of separate": 1.5 * S["shared"]["b3"] <= S["copy_all"]["b3"] <= 3 * S["shared"]["b3"] and S["copy_all"]["b3"] < 0.5 * S["fresh_w"]["b3"],
              "2 copy_all compute >= 3x separate and > open": S["copy_all"]["ratio"] >= 3 and S["copy_all"]["ratio"] > S["shared"]["ratio"],
              "3 copy_all memory >= 3x separate": S["copy_all"]["mem"] >= 3,
              "4 copy_relsub memory < 1.6x and compute < 3x separate": S["copy_relsub"]["mem"] < 1.6 and S["copy_relsub"]["ratio"] < 3,
              "5 every arm right on every seed": all(S[a]["right"] == len(sel) for a in ARMS)}
    for k, v in claims.items(): print("HELD " if v else "WRONG", k)
