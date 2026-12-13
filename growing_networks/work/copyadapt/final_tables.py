"""final_tables.py: markdown tables for the handoff, from the registered rows (tags main, less, relsub, hf, lad, unrel)."""
import sys, json
from report1 import *
from report4 import srat
f = lambda x: f"{x:.2f}" if x < 100 else f"{x:.0f}"
def comb(m): return 0.6 * med(m["ratio_sep"]) + 0.4 * med(m["memory_ratio"])
def line(name, m, rows, key=None):
    st = [v for v in m.get("b3_steps", []) if v is not None]
    return f"| {name} | {int(sum(m['all_right']))}/{len(m['all_right'])} | " + " | ".join(f"{med([v for v in m[k] if v is not None]):.0f}" if k in m and any(v is not None for v in m[k]) else "-" for k in ("b2_steps", "b3_steps", "b4_steps")) + f" | {med(m['compute']):.2e} | {f(med(m['ratio_sep']))} | {f(med(m['ratio_s1'])) if 'ratio_s1' in m else '-'} | {f(med(m['memory_ratio']))} | {f(comb(m))} |"
H = "| Arm | all right | B2 steps | B3 steps | B4 steps | compute (multiply-adds) | x separate | x S1 | memory x separate | combined (0.6 compute + 0.4 memory) |\n|---|---|---|---|---|---|---|---|---|---|"
a = R("nested"); b = R("nested", 4, "less"); c = R("nested", 4, "relsub"); d = R("nested", 4, "hf")
rows = {sd: dict(a[sd], **{k: v for k, v in b[sd].items() if k not in a[sd]}, **{k: v for k, v in c[sd].items() if k not in a[sd] and k not in b[sd]}, **{k + "_hfx" if k != "fresh_w" else "x": v for k, v in d[sd].items()}) for sd in a}
print("### B1..B4 (seeds 300-309)\n" + H)
for lab, arm in [("separate (fresh_w, every trick)", "fresh_w"), ("separate tuned (S1)", "s1"), ("open weights with lessons", "shared"), ("frozen, read old neurons (+ warm head)", "frozen"), ("copy all old neurons", "copy_all"), ("copy all hidden (same as last network here)", "copy_allhidden"), ("copy all, merge back (eps 0.5)", "copy_allmerge"),
                 ("copy related neurons, read related network", "copy_related"), ("same, fresh neurons read own inputs only", "copy_related_fc"), ("copy last layer only", "copy_lastlayer"), ("copy last network", "copy_lastnetr"), ("copy related neurons, read only them", "copy_relsub"), ("same, fresh neurons at step size 0.1", "copy_relsub_hfx")]:
    m = measures(rows, arm)
    if m: print(line(lab, m, rows))
rows = R("ladder", 16, "lad"); r2 = R("ladder", 16, "relsub"); r3 = R("ladder", 16, "hf")
rows = {sd: dict(rows[sd], copy_relsub=r2[sd]["copy_relsub"], copy_relsub_hf=r3[sd]["copy_relsub_hf"]) for sd in rows}
print("\n### Ladder, 16 tasks (seeds 300-309; copy all hidden and copy last network on 300-302 only)\n" + H)
for lab, arm in [("separate (fresh_w)", "fresh_w"), ("frozen, read all old neurons", "frozen"), ("read related network frozen", "copy_frozenrel"), ("copy related neurons, read related network", "copy_related"), ("same, fresh neurons read own inputs only", "copy_related_fc"), ("copy related neurons, read only them", "copy_relsub"), ("same, fresh neurons at step size 0.1", "copy_relsub_hf"), ("copy all hidden", "copy_allhidden"), ("copy last network", "copy_lastnetr")]:
    m = measures(rows, arm)
    if m: print(line(lab, m, rows))
for n in (4, 8, 16):
    u = R("ops", n, "unrel"); h = R("ops", n, "hf")
    rows = {sd: dict(u[sd], copy_relsub_hf=h[sd]["copy_relsub_hf"]) for sd in u if sd in h}
    print(f"\n### Unrelated operations, {n} tasks (seeds 300-304)\n| Arm | all right | compute | x separate | memory x separate | combined | later-task steps / separate's |\n|---|---|---|---|---|---|---|")
    for lab, arm in [("separate (fresh_w)", "fresh_w"), ("read related network frozen", "copy_frozenrel"), ("copy related, read related network", "copy_related"), ("same, fresh read own only", "copy_related_fc"), ("copy related, read only them", "copy_relsub"), ("same, fresh at step size 0.1", "copy_relsub_hf"), ("copy last layer", "copy_lastlayer"), ("copy all hidden", "copy_allhidden")]:
        m = measures(rows, arm)
        if not m: continue
        print(f"| {lab} | {int(sum(m['all_right']))}/{len(m['all_right'])} | {med(m['compute']):.2e} | {f(med(m['ratio_sep']))} | {f(med(m['memory_ratio']))} | {f(comb(m))} | {f(med(srat(rows, arm))) if arm != 'fresh_w' else '-'} |")
