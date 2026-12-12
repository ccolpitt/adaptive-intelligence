"""s009: does zero-shot accuracy on never-trained combinations rise with the number of trained
combinations? Same family, instruction coding and arms as s008 (e7_instruction.py), H = 32.
Held-back: the same 6 combinations per run; trained: the next n_train of the shuffled list
(n_train in 6, 12, 18, 26). Run: taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e8_scale.py [--table|--register|--report]
"""
import argparse, json, sys, statistics as st
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
import sio, e7_instruction as e7
from swarm import protocol
EID = "s009-instruction-scale"; OUT = HERE / "e8_runs.jsonl"; NS = [6, 12, 18, 26]; ARMS = e7.ARMS; SEEDS = list(range(10)); H = 32


def run(arm, n_train, seed):
    tasks = sio.struct_tasks(); rng = np.random.default_rng(1000 + seed)
    perm = rng.permutation(len(tasks)); ho = [tasks[i] for i in perm[:6]]; tr = [tasks[i] for i in perm[6:6 + n_train]]
    order = tr + ho
    net = e7.NetI(arm, order, seed, H)
    X, Y, tid, w = sio.pack(tr)
    r = sio.train(net, X, Y, tid, w, lr=0.1, max_steps=2000)
    Xh, Yh, tidh, _ = sio.pack(ho); tidh = tidh + len(tr)
    with torch.no_grad():
        out, _ = net.forward(Xh, tidh, hard=True); pred = (out > 0).float()
        per = [float((pred[tidh == len(tr) + j] == Yh[tidh == len(tr) + j]).float().mean()) for j in range(len(ho))]
    tab = np.array([t.table for t in tr], dtype=float); maj = (tab.mean(0) > 0.5).astype(float)
    base = float(np.mean([np.mean(maj == np.array(t.table)) for t in ho]))
    C = [np.array(e7.code(t.name)) for t in tr]
    nn = float(np.mean([np.mean(np.array(tr[int(np.argmin([np.abs(c - np.array(e7.code(t.name))).sum() for c in C]))].table) == np.array(t.table)) for t in ho]))
    return dict(arm=arm, n_train=n_train, seed=seed, train_learned=int((r["acc"][:len(tr)] == 1).sum()), heldout_acc=float(np.mean(per)),
                heldout_learned=int(sum(p == 1.0 for p in per)), base=base, nn=nn, compute=r["compute"])


def rows(): return [json.loads(l) for l in OUT.read_text().splitlines()] if OUT.exists() else []


def prediction():
    return {"all": [
        {"measure": "heldout_acc_n26", "arm": "ihgates", "is": ">", "than_arm": "ihgates_n6_ref", "times": 1.0},
        {"measure": "heldout_acc_n26", "arm": "igates", "is": ">", "value": 0.8},
        {"measure": "heldout_acc_n6", "arm": "igates", "is": "<", "value": 0.7},
    ]}


def results():
    out = {"arms": {a: {} for a in ARMS + ["ihgates_n6_ref"]}}
    for r in sorted(rows(), key=lambda r: r["seed"]):
        a = out["arms"][r["arm"]]; a.setdefault(f"heldout_acc_n{r['n_train']}", []).append(r["heldout_acc"]); a.setdefault(f"heldout_learned_n{r['n_train']}", []).append(r["heldout_learned"])
        if r["arm"] == "ihgates" and r["n_train"] == 6: out["arms"]["ihgates_n6_ref"].setdefault("heldout_acc_n26", []).append(r["heldout_acc"])
    return out


def table():
    rs = rows(); print("arm      trained combinations  trained all learned (mean)  held-back accuracy zero-shot (mean)  exactly right of 6 (mean)  pattern-majority baseline  nearest-instruction")
    for arm in ARMS:
        for n in NS:
            q = [r for r in rs if r["arm"] == arm and r["n_train"] == n]
            if q: print(f"{arm:<9}{n:<14}{st.mean(r['train_learned'] for r in q):>10.1f}{st.mean(r['heldout_acc'] for r in q):>24.3f}{st.mean(r['heldout_learned'] for r in q):>24.2f}{st.mean(r['base'] for r in q):>18.3f}{st.mean(r['nn'] for r in q):>14.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); [ap.add_argument(f"--{k}", action="store_true") for k in ("table", "register", "report")]; a = ap.parse_args()
    if a.register:
        protocol.register(dict(id=EID, agent="shared-io", question="Does zero-shot accuracy on never-trained combinations rise with the number of trained combinations (6, 12, 18, 26 of 32)?",
            hypothesis="With more trained combinations each part of the instruction (base function, negation of each input) is seen with more partners, so a new combination is closer to known ones; accuracy should rise with scale. Six trained combinations are too few to pin down the parts.",
            prediction=prediction(), arms={x: x for x in ARMS} | {"ihgates_n6_ref": "ihgates with 6 trained combinations (reference for the scale comparison)"}, tasks=[t.name for t in sio.struct_tasks()],
            representation="logic bits +-1; instruction nodes +-1; one logit", seeds=SEEDS, budget=dict(max_steps=2000, H=H, n_train=NS), command="taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e8_scale.py",
            script="growing_networks/work/shared_io/e8_scale.py", components=protocol.component_versions([]), source="s008"))
    elif a.table: table()
    elif a.report:
        r = results(); print(json.dumps(protocol.judge(prediction(), r), indent=1, default=str)); protocol.report(EID, r, notes="rows: growing_networks/work/shared_io/e8_runs.jsonl")
    else:
        done = {(r["arm"], r["n_train"], r["seed"]) for r in rows()}
        for n in NS:
            for arm in ARMS:
                for seed in SEEDS:
                    if (arm, n, seed) in done: continue
                    with OUT.open("a") as f: f.write(json.dumps(run(arm, n, seed)) + "\n")
