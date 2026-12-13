"""run.py TAG SEEDS 'json hp' [family n]  -> rows_TAG.json (resumable). Arms: fresh_w (separate, grown, warm-up) and the grown shared net.
Each row: one seed, fresh_w and 'g' (this learner with the given hp)."""
import sys, json, os, time
sys.dont_write_bytecode = True
from gs import *
from crun import fam2, run_arm, UC


def get_tasks(fam, n):
    return fam2(fam, n)


def main(tag, seeds, hp, fam="nested", n=4, arms=("fresh_w", "g"), outdir=None):
    out = (outdir or os.path.dirname(os.path.abspath(__file__))) + f"/rows_{tag}.json"
    rows = json.load(open(out)) if os.path.exists(out) else {}
    tasks = get_tasks(fam, n); state = {"shared_cfg": json.load(open(UC / "sh_a_brackets_4_easy_hard.json"))}
    for sd in seeds:
        cur = rows.get(str(sd), {})
        for arm in arms:
            if arm in cur: continue
            t0 = time.time()
            if arm == "g": r = teach(tasks, sd, hp); cur[arm] = dict(all_ok=r["all_ok"], compute=r["compute"], memory=r["memory"], N=r["N"], bill=r["bill"], stages=r["stages"])
            else: cur[arm] = run_arm(arm, fam, n, tasks, sd, {}, state)
            cur[arm]["seconds"] = time.time() - t0; rows[str(sd)] = cur; json.dump(rows, open(out, "w"))
    return rows


def summarize(rows, arm="g", base="fresh_w"):
    import numpy as np
    sel = [r for r in rows.values() if arm in r and base in r]
    ratios = [r[arm]["compute"] / r[base]["compute"] for r in sel]
    steps = {}
    for r in sel:
        for s in r[arm]["stages"]: steps.setdefault(s["task"], []).append(s["steps"])
    return dict(n=len(sel), right=sum(r[arm]["all_ok"] for r in sel), ratio_med=float(np.median(ratios)), ratio_min=float(min(ratios)), ratio_max=float(max(ratios)),
                steps={k: float(np.median(v)) for k, v in steps.items()}, N=float(np.median([r[arm].get("N", 0) for r in sel])))


if __name__ == "__main__":
    tag = sys.argv[1]; seeds = [int(s) for s in sys.argv[2].split(",")]; hp = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    fam = sys.argv[4] if len(sys.argv) > 4 else "nested"; n = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    rows = main(tag, seeds, hp, fam, n)
    print(tag, hp, summarize({k: v for k, v in rows.items() if int(k) in seeds}), flush=True)
