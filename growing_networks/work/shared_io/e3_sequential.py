"""s003: does gating protect old tasks on its own? Tasks are taught one after another, each
trained alone until learned (answers right with switched-off nodes truly off) or 600 steps.
After the last task every task is tested. Arms differ in how the task is named and in what is
protected: nothing, nodes switched on for an old task are frozen ('freeze_used'), or every node's
weights are frozen and only a new output column is learned ('freeze_all', the frozen-body control).

Run: taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e3_sequential.py [--table]
"""
import argparse, json, sys, statistics as st
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
import sio

ARMS = [("sep", "none", 0.0), ("sep", "freeze_all", 0.0), ("inputs", "none", 0.0),
        ("gate", "none", 0.0), ("gate", "freeze_used", 0.0),
        ("gates", "none", 0.0), ("gates", "freeze_used", 0.0), ("gates", "none", 0.05),
        ("vectors", "none", 0.0), ("vectors", "freeze_used", 0.0)]
SIZES = {8: 12, 16: 16}
SEEDS = list(range(10))
OUT = HERE / "e3_runs.jsonl"


def run(n, arm, prot, sparse, seed):
    tasks = sio.TASKS8 if n == 8 else sio.TASKS16
    rng = np.random.default_rng(seed)
    order = [tasks[i] for i in rng.permutation(len(tasks))]
    H = SIZES[n]
    net = sio.Net(arm, n, seed, hid=H)
    frozen = torch.zeros(H, dtype=torch.bool)
    if prot == "freeze_all":
        frozen[:] = False  # become all-frozen after the first task
    compute, taught_ok, first_ok = 0.0, 0, []
    done = []
    for ti, t in enumerate(order):
        slot = [x.name for x in tasks].index(t.name)
        X, Y, _, w = sio.pack([t])
        tid = torch.full((len(Y),), slot, dtype=torch.long)
        fz = frozen if bool(frozen.any()) else None
        r = sio.train(net, X, Y, tid, w, lr=0.1, max_steps=600, sparsity=sparse, frozen_nodes=fz)
        compute += r["compute"]
        ok = bool(r["acc"][slot] == 1)
        taught_ok += ok
        done.append(slot)
        if prot == "freeze_all" and ti == 0:
            frozen[:] = True
        if prot == "freeze_used" and net.arm in ("gate", "gates", "vectors", "vector", "hgate", "hgates"):
            with torch.no_grad():
                g = net.gates(torch.tensor([slot]))[0]
                frozen |= (g.abs() > 0.5)
    Xa, Ya, tida, _ = sio.pack(tasks)
    acc, gm = sio.evaluate(net, Xa, Ya, tida, hard=True)
    kept = int((acc == 1).sum())
    share = float(sio.firing_share(net, None).mean())
    return dict(n=n, arm=arm, prot=prot, sparse=sparse, seed=seed, taught_ok=taught_ok, kept_final=kept,
                mean_acc=float(acc.mean()), compute=compute, memory=net.n_params(), fire=share,
                frozen_nodes=int(frozen.sum()))


def table():
    rows = [json.loads(l) for l in OUT.read_text().splitlines()]
    print("n  arm      protection   sparsity  taught-learned(mean)  kept at end(mean)  runs with all kept  mean accuracy  compute(med,1e6)  fire  frozen nodes")
    for n in (8, 16):
        for arm, prot, sp in ARMS:
            rs = [r for r in rows if r["n"] == n and r["arm"] == arm and r["prot"] == prot and r["sparse"] == sp]
            if not rs: continue
            print(f"{n:<3}{arm:<9}{prot:<13}{sp:<9}{st.mean(r['taught_ok'] for r in rs):>9.2f}{st.mean(r['kept_final'] for r in rs):>20.2f}"
                  f"{sum(r['kept_final'] == n for r in rs):>14}/{len(rs):<3}{st.mean(r['mean_acc'] for r in rs):>10.3f}"
                  f"{st.median(r['compute'] for r in rs)/1e6:>16.2f}{st.mean(r['fire'] for r in rs):>9.2f}{st.mean(r['frozen_nodes'] for r in rs):>8.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if a.table: table(); sys.exit()
    done = set()
    if OUT.exists():
        done = {(r["n"], r["arm"], r["prot"], r["sparse"], r["seed"]) for r in map(json.loads, OUT.read_text().splitlines())}
    for n in (8, 16):
        for arm, prot, sp in ARMS:
            for seed in SEEDS:
                if (n, arm, prot, sp, seed) in done: continue
                row = run(n, arm, prot, sp, seed)
                with OUT.open("a") as f: f.write(json.dumps(row) + "\n")
    print("done")
