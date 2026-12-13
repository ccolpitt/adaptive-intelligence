import sys
from crun import *
HP = {"all": {"lr_copy": 0.01, "lr_fresh_copy": 0.01, "n0_copy": 16, "window_copy": 1}, "copy_relsub_hf": {"frac": 0.5}, "copy_relsub": {"frac": 0.5}}
state = {"shared_cfg": None}
for famname, n, seeds in [("nested", 4, (100, 101, 102)), ("ops", 8, (100, 101, 102))]:
    tasks = fam2(famname, n)
    for arm in ["fresh_w", "copy_relsub", "copy_relsub_hf"]:
        rs = [run_arm(arm, famname, n, tasks, sd, HP, state) for sd in seeds]
        print(famname, n, arm, "ok", sum(r["all_ok"] for r in rs), "med compute %.2e" % np.median([r["compute"] for r in rs]), "mem", int(np.median([r["memory"] for r in rs])), [[s["steps"] for s in r["stages"]] for r in rs][:2], flush=True)
