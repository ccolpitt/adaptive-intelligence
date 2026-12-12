"""s006: hard gates. The multiplier is exactly 0 or 1 (hgate) or -1, 0, +1 (hgates) in the forward
pass, with the gradient passed straight through to the learned gate number. A switched-off node then
gets EXACTLY zero gradient from the task. Two questions: (a) do hard gates name tasks as well as
soft ones in the size sweep of s001, and (b) do they protect old tasks in the one-after-another test of s003?
Run: taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e5_hard.py [--table | --report | --register]
"""
import argparse, json, sys, statistics as st
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
import sio, e3_sequential as e3
from swarm import protocol
EID = "s006-hard-gates"
OUT = HERE / "e5_runs.jsonl"
ARMS = ["hgate", "hgates"]
SIZES = {8: [4, 6, 8], 16: [6, 8, 12]}
SEEDS = list(range(10))


def rows():
    return [json.loads(l) for l in OUT.read_text().splitlines()] if OUT.exists() else []


def run():
    done = {(r["kind"], r["n"], r["arm"], r.get("H"), r.get("prot"), r["seed"]) for r in rows()}
    for n in (8, 16):
        tasks = sio.TASKS8 if n == 8 else sio.TASKS16
        X, Y, tid, w = sio.pack(tasks)
        for H in SIZES[n]:
            for arm in ARMS:
                for seed in SEEDS:
                    if ("joint", n, arm, H, None, seed) in done: continue
                    net = sio.Net(arm, n, seed, hid=H)
                    r = sio.train(net, X, Y, tid, w, lr=0.1, max_steps=1000)
                    row = dict(kind="joint", n=n, arm=arm, H=H, prot=None, seed=seed, learned=int((r["acc"] == 1).sum()),
                               steps=r["steps"], compute=r["compute"], memory=net.n_params(), fire=float(sio.firing_share(net, None).mean()))
                    with OUT.open("a") as f: f.write(json.dumps(row) + "\n")
        for arm in ARMS:
            for prot in ("none", "freeze_used"):
                for seed in SEEDS:
                    if ("seq", n, arm, None, prot, seed) in done: continue
                    r = e3.run(n, arm, prot, 0.0, seed)
                    row = dict(kind="seq", n=n, arm=arm, H=e3.SIZES[n], prot=prot, seed=seed, learned=r["kept_final"],
                               taught_ok=r["taught_ok"], compute=r["compute"], fire=r["fire"], memory=r["memory"])
                    with OUT.open("a") as f: f.write(json.dumps(row) + "\n")


def results():
    rs = rows(); out = {"arms": {}}
    s1 = [json.loads(l) for l in (HERE / "e1_runs.jsonl").read_text().splitlines()]
    s3 = [json.loads(l) for l in (HERE / "e3_runs.jsonl").read_text().splitlines()]
    for r in sorted(rs, key=lambda r: r["seed"]):
        a = out["arms"].setdefault(r["arm"], {})
        if r["kind"] == "joint":
            a.setdefault(f"learned_n{r['n']}_h{r['H']}", []).append(r["learned"]); a.setdefault(f"fire_n{r['n']}_h{r['H']}", []).append(r["fire"])
        else:
            a.setdefault(f"kept_{r['prot']}_n{r['n']}", []).append(r["learned"])
    for r in sorted(s1, key=lambda r: r["seed"]):    # soft-gate comparators from s001 / s003 under the same names
        if r["arm"] in ("gate", "gates"):
            a = out["arms"].setdefault("soft_" + r["arm"], {}); a.setdefault(f"learned_n{r['n']}_h{r['H']}", []).append(r["learned_hard"])
    for r in sorted(s3, key=lambda r: r["seed"]):
        if r["arm"] in ("gate", "gates") and r["sparse"] == 0.0:
            a = out["arms"].setdefault("soft_" + r["arm"], {}); a.setdefault(f"kept_{r['prot']}_n{r['n']}", []).append(r["kept_final"])
    return out


def prediction():
    P = [  # hard 0/1 gate learns at least as many tasks as the soft 0..1 gate where the soft one struggles
        {"measure": "learned_n8_h6", "arm": "hgate", "is": ">", "than_arm": "soft_gate", "stat": "mean"},
        {"measure": "learned_n8_h4", "arm": "hgates", "is": ">=", "value": 8, "stat": "min"},
        # exact zero gradient for switched-off nodes is still not enough to keep old tasks without freezing
        {"measure": "kept_none_n8", "arm": "hgates", "is": "<", "value": 8},
        {"measure": "kept_none_n8", "arm": "hgate", "is": "<", "value": 8},
    ]
    return {"all": P}


def table():
    rs = rows()
    print("kind  n  arm      H  all-learned/runs  mean learned  fire   [seq: mean tasks kept at the end, runs keeping all]")
    for kind in ("joint", "seq"):
        for n in (8, 16):
            for arm in ARMS:
                for key in sorted({(r["H"] if kind == "joint" else r["prot"]) for r in rs if r["kind"] == kind and r["n"] == n}, key=str):
                    q = [r for r in rs if r["kind"] == kind and r["n"] == n and r["arm"] == arm and (r["H"] if kind == "joint" else r["prot"]) == key]
                    if q: print(f"{kind:<6}{n:<3}{arm:<9}{key!s:<12}{sum(r['learned'] == n for r in q)}/{len(q):<5}{st.mean(r['learned'] for r in q):>8.2f}{st.mean(r['fire'] for r in q):>8.2f}"
                                f"{'  taught ok ' + format(st.mean(r['taught_ok'] for r in q), '.2f') if kind == 'seq' else ''}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--table", action="store_true"); ap.add_argument("--register", action="store_true"); ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.register:
        protocol.register(dict(id=EID, agent="shared-io", question="Do gates that are exactly 0/1 (or -1/0/+1) in the forward pass, so that a switched-off node gets exactly zero gradient, name tasks as well as soft gates and protect old tasks taught later?",
            hypothesis="Hard gates learn at least as well as soft ones, but protection stays partial because switched-on nodes shared by two tasks still change.",
            prediction=prediction(), arms={"hgate": "0/1 gate, straight-through gradient", "hgates": "-1/0/+1 gate, straight-through gradient"},
            tasks=[t.name for t in sio.TASKS16], representation="logic bits +-1; one logit; cross-entropy", seeds=SEEDS,
            budget=dict(max_steps=1000, sizes=SIZES, steps_per_task=600), command="taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e5_hard.py",
            script="growing_networks/work/shared_io/e5_hard.py", components=protocol.component_versions([]), source="Bengio et al 2013 straight-through estimator (from memory, not checked)"))
    elif a.table: table()
    elif a.report:
        r = results(); print(json.dumps(protocol.judge(prediction(), r), indent=1, default=str)); protocol.report(EID, r, notes="rows: growing_networks/work/shared_io/e5_runs.jsonl")
    else: run()
