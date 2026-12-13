"""gp09: the calculator task and bracket task 1 (B1) with the grow-then-remove policy, on the core network.

Questions and answers come from work/brackets/data.py (read only). Inputs are the 0/1 one-hot layouts used there;
the answer is the output neuron with the largest value (targets +1 for the right answer, -1 for the others,
tanh outputs, squared error). Mastery = every question answered right. Neurons are removed by trial; single connections are not
(hundreds of connections times a trial each is too slow for this budget).

  python vec.py            register, run, report (results/gp09.json)
  python vec.py --dry --tag X --seeds ...
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "growing_networks/work/brackets")); sys.path.insert(0, str(ROOT / "growing_networks/work/growth"))
from gp import add_neuron, ORIG, ORIG_RANDOM
from lib import grad_norm
from ma import fresh
from swarm import protocol
import data as bdata

HERE = Path(__file__).resolve().parent
EID = "gp09"
SEEDS = list(range(9800, 9804))
TASKS = ["calc", "B1"]
MAXS = 4000
SMALLEST_FIXED = {"calc": 8, "B1": 6}   # work/brackets/b001_results.json, 'add' arm, first size with >= 8 of 10 runs learning (Adam, layered)


def load(name):
    d = bdata.task(name)
    return d["x"].numpy().astype(float), d["y"].numpy().astype(float)


def mastered(net, x, y):
    return bool((net.run(x).argmax(1) == y.argmax(1)).all())


def grow(x, y, rng, P, max_steps, h0=0):
    net = fresh(x.shape[1], y.shape[1], rng)
    for _ in range(h0):
        add_neuron(net, x, y, rng, dict(start="random", scale=0.3, ncand=1), None)
    net.track_work = True
    errs, gns, last = [], [], 0
    for step in range(1, max_steps + 1):
        if mastered(net, x, y):
            return net, step - 1
        e, g = grad_norm(net, x, y)
        errs.append(e); gns.append(g)
        net.gradient_step(x, y, 0.5)
        if mastered(net, x, y):
            return net, step
        w = P["window"]
        if h0 == 0 and step - last >= w and step >= w and errs[-1] > (1 - P["drop"]) * errs[-w]:
            esc = P["gate"] and len(gns) > 50 and gns[-1] > 1e-8 and gns[-1] > 1.05 * gns[-51]
            if not esc and net.n_hidden < P["max_hidden"]:
                add_neuron(net, x, y, rng, P, None)
                last = step
    return net, None


def retrain_ok(net, x, y, steps):
    for s in range(steps + 1):
        if mastered(net, x, y):
            return True
        if s == steps:
            break
        net.gradient_step(x, y, 0.5)
    return False


def remove_nodes(net, x, y, R=300):
    spent = 0
    while True:
        base = (net.run(x).argmax(1) == y.argmax(1)).mean()
        drop = {n: base - (net.run(x, silence=(n,)).argmax(1) == y.argmax(1)).mean() for n in net.hidden_ids}
        took = False
        for n in sorted(net.hidden_ids, key=lambda n: drop[n]):
            c = net.copy(); c.track_work = True; c.remove_node(n)
            m0, a0 = c.compute()
            ok = retrain_ok(c, x, y, R)
            m1, a1 = c.compute()
            spent += (m1 - m0) + (a1 - a0)
            if ok:
                net, took = c, True
                break
        if not took:
            return net, spent


ARMS = {
    "lined_up_start_wait100_then_remove_neurons": dict(P=dict(ORIG, max_hidden=12), remove=True),
    "random_start_0.1_wait200_then_remove_neurons": dict(P=dict(ORIG_RANDOM, max_hidden=12), remove=True),
    "lined_up_start_wait100_no_removal": dict(P=dict(ORIG, max_hidden=12), remove=False),
    "fixed_at_smallest_known_size": dict(P=None, remove=False),
}


def run_cell(task, seed, spec):
    x, y = load(task)
    rng = np.random.default_rng(seed)
    if spec["P"] is None:
        net, st = grow(x, y, rng, dict(ORIG, max_hidden=SMALLEST_FIXED[task]), MAXS, h0=SMALLEST_FIXED[task])
    else:
        net, st = grow(x, y, rng, spec["P"], MAXS)
    m, a = net.compute(); gc = m + a
    h0 = net.n_hidden; spent = 0
    if spec["remove"] and st is not None:
        net, spent = remove_nodes(net, x, y)
    return dict(learned=int(st is not None and mastered(net, x, y)), steps=st, grown_hidden=h0, hidden=net.n_hidden, conn=net.n_connections,
                grow_compute=gc, removal_compute=spent, compute=gc + spent)


def execute(seeds):
    res = {"arms": {a: {} for a in ARMS}}
    for task in TASKS:
        for arm, spec in ARMS.items():
            rows = [run_cell(task, s, spec) for s in seeds]
            for m in rows[0]:
                res["arms"][arm][f"{m}:{task}"] = [r[m] for r in rows]
            r = res["arms"][arm]; st = sorted(v for v in r[f"steps:{task}"] if v is not None)
            print(f"{task:<6}{arm:<48} learned {sum(r['learned:'+task])}/{len(seeds)} grown hidden {np.bincount(r['grown_hidden:'+task]).tolist()} final hidden {np.bincount(r['hidden:'+task]).tolist()} "
                  f"med steps {st[len(st)//2] if st else None} med compute {int(np.median(r['compute:'+task]))} [{time.strftime('%H:%M:%S')}]", flush=True)
    return res


PRED = {"all": [
    {"measure": "learned:calc", "arm": "lined_up_start_wait100_then_remove_neurons", "is": ">=", "value": 0.8, "stat": "mean"},
    {"measure": "learned:B1", "arm": "lined_up_start_wait100_then_remove_neurons", "is": ">=", "value": 0.8, "stat": "mean"},
    {"measure": "hidden:calc", "arm": "lined_up_start_wait100_then_remove_neurons", "is": "<=", "value": 8.0, "stat": "median"},
    {"measure": "hidden:B1", "arm": "lined_up_start_wait100_then_remove_neurons", "is": "<=", "value": 6.0, "stat": "median"},
]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--tag", default="x"); ap.add_argument("--seeds", type=int, nargs="*")
    a = ap.parse_args()
    seeds = a.seeds or SEEDS
    if not a.dry:
        protocol.register(dict(
            id=EID, agent="growprune",
            question="On the calculator task and on bracket task 1 (B1), does growing with a lined-up new neuron and removing neurons by trial learn the task on at least 8 of 10 starts and end at or below the smallest fixed-size network that learned it on 8 of 10 (8 hidden neurons for the calculator, 6 for B1)?",
            hypothesis="The policy that reached the smallest network on two- and three-input tasks carries over: it learns both tasks and removal brings the size down to at most the smallest fixed size, because removal tests each neuron by retraining.",
            prediction=PRED, arms={k: json.dumps({"P": v["P"], "remove": v["remove"]}) for k, v in ARMS.items()}, tasks=TASKS, representation="one-hot inputs, tanh outputs target +1/-1, answer = largest output",
            seeds=seeds, budget={"max_steps": MAXS, "max_hidden": 12, "retrain_steps_per_trial": 300},
            command="cd growing_networks/work/growprune && python vec.py", script="growing_networks/work/growprune/vec.py",
            components=protocol.component_versions(["network", "experiment protocol", "verdict calculator"]),
            follows=["gp05", "b001-smallest"]))
    t0 = time.time()
    res = execute(seeds)
    j = protocol.judge(PRED, res); print("verdict:", j["verdict"], "minutes", round((time.time() - t0) / 60, 1))
    out = HERE / "results" / (f"dry_{EID}_{a.tag}.json" if a.dry else f"{EID}.json")
    json.dump(res, open(out, "w"))
    if not a.dry:
        protocol.report(EID, res)
        protocol.post("growprune", "finding", f"{EID}: verdict {j['verdict']}. See growing_networks/records/experiments.jsonl and swarm/agents/growprune/handoff.md.", stream="growing networks", refs=[EID])


if __name__ == "__main__":
    main()
