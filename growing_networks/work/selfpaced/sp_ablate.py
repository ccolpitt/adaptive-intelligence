"""sp007: on the different-operations family, the same network (shared hidden layer, private answer group per task, step size 0.1)
taught by laid-out practice instead of by the self-paced learner. Usage: sp_ablate.py tune <n> | eval <n> <seeds> <fixed_all size> <fixed_slip size> <sp_fix size>"""
import sys, os, json
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/unrelated")
import numpy as np
import sp
from ur import family
mode, n = sys.argv[1], int(sys.argv[2])
ts = family("c_ops", n)
tasks = {t["name"]: (t["x"][:, t["cols"]].numpy().astype(float), t["y"][:, t["ycols"]].numpy().astype(float), np.ones(len(t["cols"]))) for t in ts}
sp.Net.__init__.__defaults__ = (0.1,)
def run(arm, H, seed):
    if arm == "fixed_all": return sp.run_fixed_all(tasks, seed, H, cap=6000)
    if arm == "fixed_slip": return sp.run_fixed_slip(tasks, seed, H, cap=6000)
    if arm == "sp_fix": return sp.run_sp(tasks, seed, H, {}, cap=20000)
    if arm == "sp_grow": return sp.run_sp(tasks, seed, 8, dict(grow=4, win=30), cap=20000)
def jl(p): return json.load(open(p)) if os.path.exists(p) else {}
if mode == "tune":
    out = f"{HERE}/abl_tune_{n}.json"; rows = jl(out)
    for arm in ("fixed_all", "fixed_slip", "sp_fix"):
        for H in (16, 24, 32, 48, 64):
            for s in (100, 101, 102, 103):
                k = f"{arm}|{H}|{s}"
                if k in rows: continue
                r = run(arm, H, s); rows[k] = dict(solved=r["solved"], w=r["work_conn"]); json.dump(rows, open(out, "w"))
            rs = [v for k, v in rows.items() if k.startswith(f"{arm}|{H}|")]
            print(n, arm, H, "solved", sum(v["solved"] for v in rs), "median %.3g" % np.median([v["w"] for v in rs]), flush=True)
else:
    seeds = [int(s) for s in sys.argv[3].split(",")]; Hs = dict(fixed_all=int(sys.argv[4]), fixed_slip=int(sys.argv[5]), sp_fix=int(sys.argv[6]), sp_grow=8)
    out = f"{HERE}/abl_eval_{n}.json"; rows = jl(out); un = json.load(open(f"{HERE}/unrel_eval_{n}.json"))
    for s in seeds:
        for arm in Hs:
            k = f"{arm}|{s}"
            if k in rows: continue
            r = run(arm, Hs[arm], s)
            rows[k] = dict(arm=arm, seed=s, solved=r["solved"], work_conn=r["work_conn"], slips=r["slips"], steps=r["steps"], H_end=r["H_end"], sep_compute=un[str(s)]["sep_compute"]); json.dump(rows, open(out, "w"))
        print(n, s, {a: round(rows[f"{a}|{s}"]["work_conn"] / rows[f"{a}|{s}"]["sep_compute"], 2) for a in Hs}, flush=True)
