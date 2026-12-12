"""s010: does the shared output keep working at 40 tasks, and how many hidden nodes does it need?
40 tasks = all 16 two-input truth tables + 24 fixed random three-input truth tables (sio.pool_tasks()).
Arms as in s001 (sep = one output per task is the control). Sizes 8..32 hidden nodes, 10 runs each, 1000 Adam steps max.
Compare the smallest size at which all 40 are learned on 10 of 10 runs with 8 tasks (s001: gates 4) and 16 tasks (8 to 12).
Run: taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e9_manytasks.py [--table|--register|--report]
"""
import argparse, json, sys, statistics as st
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
import sio
from swarm import protocol
EID = "s010-forty-tasks"; OUT = HERE / "e9_runs.jsonl"; ARMS = ["sep", "inputs", "gates", "hgates", "vectors"]; SIZES = [8, 12, 16, 24, 32]; SEEDS = list(range(10))


def rows(): return [json.loads(l) for l in OUT.read_text().splitlines()] if OUT.exists() else []


def prediction():
    return {"all": [
        {"measure": "learned_h16", "arm": "gates", "is": ">=", "value": 40, "stat": "min"},
        {"measure": "learned_h16", "arm": "inputs", "is": "<", "value": 40, "stat": "median"},
        {"measure": "learned_h8", "arm": "sep", "is": "<", "value": 40, "stat": "median"},
    ]}


def results():
    out = {"arms": {a: {} for a in ARMS}}
    for r in sorted(rows(), key=lambda r: r["seed"]):
        a = out["arms"][r["arm"]]; a.setdefault(f"learned_h{r['H']}", []).append(r["learned"]); a.setdefault(f"compute_h{r['H']}", []).append(r["compute"]); a.setdefault(f"fire_h{r['H']}", []).append(r["fire"])
    return out


def table():
    rs = rows(); print("arm      H   all 40 learned  mean learned  steps(med)  compute(med,1e6)  memory  fire")
    for H in SIZES:
        for arm in ARMS:
            q = [r for r in rs if r["arm"] == arm and r["H"] == H]
            if q: print(f"{arm:<9}{H:<4}{sum(r['learned'] == 40 for r in q):>3}/{len(q):<10}{st.mean(r['learned'] for r in q):>8.2f}{st.median(r['steps'] for r in q):>10.0f}{st.median(r['compute'] for r in q)/1e6:>13.2f}{q[0]['memory']:>9}{st.mean(r['fire'] for r in q):>7.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); [ap.add_argument(f"--{k}", action="store_true") for k in ("table", "register", "report")]; a = ap.parse_args()
    if a.register:
        protocol.register(dict(id=EID, agent="shared-io", question="Does one shared yes/no output keep serving 40 logic tasks, and does the number of hidden nodes needed grow more slowly than the number of tasks?",
            hypothesis="Signed gates share hidden nodes between tasks, so the hidden nodes needed grow more slowly than the task count (4 for 8 tasks, 12 or fewer for 40). An output per task needs fewer steps but more stored numbers.",
            prediction=prediction(), arms={x: x for x in ARMS}, tasks=[t.name for t in sio.pool_tasks()], representation="logic bits +-1 (0 absent); one logit; cross-entropy",
            seeds=SEEDS, budget=dict(max_steps=1000, sizes=SIZES, optimiser="Adam lr 0.1"), command="taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e9_manytasks.py",
            script="growing_networks/work/shared_io/e9_manytasks.py", components=protocol.component_versions([]), source="s001"))
    elif a.table: table()
    elif a.report:
        r = results(); print(json.dumps(protocol.judge(prediction(), r), indent=1, default=str)); protocol.report(EID, r, notes="rows: growing_networks/work/shared_io/e9_runs.jsonl")
    else:
        tasks = sio.pool_tasks(); X, Y, tid, w = sio.pack(tasks); n = len(tasks)
        done = {(r["arm"], r["H"], r["seed"]) for r in rows()}
        for H in SIZES:
            for arm in ARMS:
                for seed in SEEDS:
                    if (arm, H, seed) in done: continue
                    net = sio.Net(arm, n, seed, hid=H); r = sio.train(net, X, Y, tid, w, lr=0.1, max_steps=1000)
                    ah, _ = sio.evaluate(net, X, Y, tid, hard=True)
                    row = dict(arm=arm, H=H, seed=seed, learned=int((ah == 1).sum()), steps=r["steps"], compute=r["compute"], memory=net.n_params(), fire=float(sio.firing_share(net, None).mean()))
                    with OUT.open("a") as f: f.write(json.dumps(row) + "\n")
