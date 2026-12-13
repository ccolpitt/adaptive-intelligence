"""sp004: the self-paced learner on finding L6's family 'different operations on the same two numbers' (unrelated's c_ops).
Usage: sp_unrel.py tune <n>      pick the learner's size and step size on tuning seeds 100-103 (writes unrel_tune_<n>.json)
       sp_unrel.py eval <n> <seeds>   learner (chosen setting) and separate networks (unrelated's cached sizes), rows in unrel_eval_<n>.json"""
import sys, os, json, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/unrelated")
import numpy as np
import sp
from ur import family, sep_cfg, alone
mode, n = sys.argv[1], int(sys.argv[2])
ts = family("c_ops", n); cfg_sep = sep_cfg("c_ops", ts)
tasks = {t["name"]: (t["x"][:, t["cols"]].numpy().astype(float), t["y"][:, t["ycols"]].numpy().astype(float), np.ones(len(t["cols"]))) for t in ts}
CONF = {"fix24": (24, dict(), 0.02), "fix48": (48, dict(), 0.02), "fix24_lr05": (24, dict(), 0.05), "fix48_lr05": (48, dict(), 0.05),
        "grow8": (8, dict(grow=4, win=30), 0.02), "grow8_lr05": (8, dict(grow=4, win=30), 0.05), "grow8_g8_lr05": (8, dict(grow=8, win=30), 0.05),
        "grow8_lr10": (8, dict(grow=4, win=30), 0.1), "grow8_g8_lr10": (8, dict(grow=8, win=30), 0.1), "fix24_lr10": (24, dict(), 0.1)}

def run(conf, seed):
    H, cfg, lr = CONF[conf]
    sp.Net.__init__.__defaults__ = (lr,)
    r = sp.run_sp(tasks, seed, H, cfg, cap=20000); r["arm"] = conf; return r

def jl(p): return json.load(open(p)) if os.path.exists(p) else {}
if mode == "tune":
    out = f"{HERE}/unrel_tune_{n}.json"; rows = jl(out)
    for conf in CONF:
        for s in (100, 101, 102, 103):
            k = f"{conf}|{s}"
            if k in rows: continue
            r = run(conf, s); rows[k] = dict(arm=conf, seed=s, solved=r["solved"], work_conn=r["work_conn"], H_end=r["H_end"], steps=r["steps"]); json.dump(rows, open(out, "w"))
        rs = [v for v in rows.values() if v["arm"] == conf]
        print(n, conf, "solved", sum(v["solved"] for v in rs), "median work_conn %.3g" % np.median([v["work_conn"] for v in rs]), "H_end", np.median([v["H_end"] for v in rs]), flush=True)
else:
    seeds = [int(s) for s in sys.argv[3].split(",")]; conf = sys.argv[4] if len(sys.argv) > 4 else None
    out = f"{HERE}/unrel_eval_{n}.json"; rows = jl(out)
    for s in seeds:
        if str(s) in rows: continue
        r = run(conf, s)
        sep = [alone(t, cfg_sep[t["name"]][0], s, lr=cfg_sep[t["name"]][1]) for t in ts]
        rows[str(s)] = dict(conf=conf, seed=s, solved=r["solved"], work=r["work"], work_conn=r["work_conn"], H_end=r["H_end"], steps=r["steps"], slips=r["slips"], parked=r["parked"],
                            params=r["params"], answer_conn=r["answer_conn"], order=r["learned_order"], sep_compute=sum(x["compute"] for x in sep), sep_ok=all(x["ok"] for x in sep),
                            sep_C=[x["C"] for x in sep], sep_params=sum(x["C"] for x in sep))
        json.dump(rows, open(out, "w"))
        print(n, s, "solved", r["solved"], "ratio %.2f" % (r["work_conn"] / rows[str(s)]["sep_compute"]), "H_end", r["H_end"], flush=True)
