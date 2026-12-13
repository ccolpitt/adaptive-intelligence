from cdh import *
import json
tasks = fam("nested", 4)
cfg = json.load(open(UC/"sh_a_brackets_4_easy_hard.json"))
for sd in (100,101):
    r = teach_sequence(tasks, cfg["N"], sd, lr=cfg["lr"])
    print("shared", sd, r["all_ok"], f"{r['compute']:.2e}", [(s['task'], s['steps'], f"{s['compute']:.1e}") for s in r["stages"]], r["C"])
    for t in tasks:
        c = s1_cfg(t); a = alone1(t, c["N"], sd, c["lr"]); print("  S1", t["name"], c["N"], c["lr"], a["steps"], f"{a['compute']:.2e}")
    tt = alone(tasks[2], cfg["N"], sd, lr=cfg["lr"]); print("  B3 alone in shared-size net", tt["steps"], f"{tt['compute']:.2e}", tt["C"])
