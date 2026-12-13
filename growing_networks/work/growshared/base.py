"""growshared step 1: separate networks grown from small with warm-up (fresh_w) and the fixed-size shared network (N=64), same ledger.
usage: base.py SEEDS OUTFILE   (rows go to OUTFILE inside this folder; copyadapt files are only read)"""
import sys, json, os, time
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/copyadapt")
from crun import *

if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1].split(",")]; out = sys.argv[2]
    rows = json.load(open(out)) if os.path.exists(out) else {}
    state = {"shared_cfg": json.load(open(UC / "sh_a_brackets_4_easy_hard.json"))}
    tasks = fam2("nested", 4)
    for sd in seeds:
        cur = rows.get(str(sd), {})
        for arm in ["fresh_w", "shared"]:
            if arm in cur: continue
            t0 = time.time(); cur[arm] = run_arm(arm, "nested", 4, tasks, sd, {}, state); cur[arm]["seconds"] = time.time() - t0
            rows[str(sd)] = cur; json.dump(rows, open(out, "w"))
            print(sd, arm, f"{cur[arm]['compute']:.3e}", cur[arm]["all_ok"], [(s["task"], s["steps"]) for s in cur[arm]["stages"]], f"{cur[arm]['seconds']:.0f}s", flush=True)
