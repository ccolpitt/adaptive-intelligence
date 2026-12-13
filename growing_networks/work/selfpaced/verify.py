"""verify.py SEEDS TAG   (selfpaced, round eleven). Other random starts; writes only verify_<TAG>.json in this folder (never a registered file).
Example: OMP_NUM_THREADS=1 taskset -c 0 ../../../.venv/bin/python -W ignore verify.py 3100,3101,3102,3103,3104 mytag
Four claims, each HELD or WRONG:
 1 ladder, 40 neurons: self-paced learner (sp_base) costs under 0.9 times the fixed order with practice only on slipped tasks (median of paired ratios)
 2 ladder, grown from 8 neurons: self-paced learner costs between 0.7 and 1.4 times separate networks grown from small with a warm-up (fresh_w)
 3 different-operations family, 16 tasks: self-paced learner (8 neurons, +4 when stuck, step 0.1) costs under 1.0 times the tuned separate networks
 4 same family, same network, fixed order with practice only on slipped tasks (32 neurons) costs over 1.2 times the separate networks
Every learner must also leave every task right. About 3 to 5 minutes for 5 seeds."""
import sys, os, json
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
G = "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growshared"
U = "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/unrelated"
sys.path.insert(0, U)
import numpy as np
import sp
seeds = [int(s) for s in sys.argv[1].split(",")]; tag = sys.argv[2]
out = f"{HERE}/verify_{tag}.json"; assert "sp0" not in os.path.basename(out)
rows = json.load(open(out)) if os.path.exists(out) else {}
med = np.median
T = sp.ladder_tasks()
# fresh_w from growshared (read only), in a separate step so its working directory change does not disturb the rest
cwd = os.getcwd(); sys.path.insert(0, G); os.chdir(G)
import final
fw = final.main("ladder", seeds, f"{HERE}/verify_{tag}_freshw.json", ["fresh_w"], 2)
os.chdir(cwd)
from ur import family, sep_cfg, alone
ts = family("c_ops", 16); cfg_sep = sep_cfg("c_ops", ts)
ct = {t["name"]: (t["x"][:, t["cols"]].numpy().astype(float), t["y"][:, t["ycols"]].numpy().astype(float), np.ones(len(t["cols"]))) for t in ts}
for s in seeds:
    if str(s) in rows: continue
    sp.Net.__init__.__defaults__ = (0.02,)
    a = sp.run_sp(T, s, 40, {}); b = sp.run_fixed_slip(T, s, 40); g = sp.run_sp(T, s, 8, dict(grow=4, win=30))
    sp.Net.__init__.__defaults__ = (0.1,)
    c = sp.run_sp(ct, s, 8, dict(grow=4, win=30), cap=20000); d = sp.run_fixed_slip(ct, s, 32, cap=6000)
    sep = [alone(t, cfg_sep[t["name"]][0], s, lr=cfg_sep[t["name"]][1]) for t in ts]
    rows[str(s)] = dict(sp40=a["work"], sp40_ok=a["solved"], slip40=b["work"], slip40_ok=b["solved"], grow=g["work_conn"], grow_ok=g["solved"], fresh_w=fw[str(s)]["fresh_w"]["compute"],
                        ops_sp=c["work_conn"], ops_sp_ok=c["solved"], ops_slip=d["work_conn"], ops_slip_ok=d["solved"], ops_sep=sum(x["compute"] for x in sep), ops_sep_ok=all(x["ok"] for x in sep))
    json.dump(rows, open(out, "w")); print(s, {k: (round(v / 1e9, 3) if isinstance(v, float) and v > 1e5 else v) for k, v in rows[str(s)].items()}, flush=True)
R = list(rows.values()); ok = lambda c: "HELD " if c else "WRONG"
q1 = med([r["sp40"] / r["slip40"] for r in R]); q2 = med([r["grow"] / r["fresh_w"] for r in R]); q3 = med([r["ops_sp"] / r["ops_sep"] for r in R]); q4 = med([r["ops_slip"] / r["ops_sep"] for r in R])
print(ok(q1 < 0.9), "1 ladder sp_base / fixed order with practice on slipped tasks, median of paired ratios", round(q1, 2))
print(ok(0.7 < q2 < 1.4), "2 ladder grown self-paced / fresh_w", round(q2, 2))
print(ok(q3 < 1.0), "3 c_ops 16 tasks self-paced / separate", round(q3, 2))
print(ok(q4 > 1.2), "4 c_ops 16 tasks laid-out practice on the same network / separate", round(q4, 2))
print(ok(all(r[k] for r in R for k in ("sp40_ok", "slip40_ok", "grow_ok", "ops_sp_ok", "ops_slip_ok", "ops_sep_ok"))), "every learner leaves every task right")
