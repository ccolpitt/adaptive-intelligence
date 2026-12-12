"""gr007: grow freely (g000 rule, which over-grows), then remove what is idle. How close to the yardstick?"""
import argparse, json
from ma import *

EXP = "gr007-grow-then-remove"
SEEDS = list(range(500, 520))
YARD = json.load(open(ROOT / "growing_networks/work/tasks/smallest_networks_summary.json"))
TASKS = {"and": tasks.AND, "or": tasks.OR, "same": tasks.SAME, "different": tasks.DIFFERENT,
         "and_then_or": tasks.AND_THEN_OR, "or_then_and": tasks.OR_THEN_AND,
         "same_ab": SAME_AB, "same_bc": SAME_BC, "parity3": PARITY3}
ARMS = {
    "grow_only": "g000 grow rule (window 200, new node N(0,0.1), no gate), nothing removed",
    "remove_nodes": "grow_only, then: try removing each hidden node (least important first); keep the removal if the task is re-mastered within 300 gradient steps; repeat",
    "remove_nodes_and_connections": "remove_nodes, then the same for each connection (weakest first)",
}


def function_number(task):
    return sum((1 << k) for k, (_, out) in enumerate(task.cases) if out[0])


def yard(task):
    row = YARD["n"][str(task.n_inputs)][str(function_number(task))]
    return row["hidden"], row["connections"]


def retrain_ok(net, task, steps=300):
    return train_mt(net, {0: task}, np.random.default_rng(0), grow=False, max_steps=steps) is not None


def prune(net, task, connections):
    changed = True
    while changed:
        changed = False
        imp = importance(net, task, 0)
        for n in sorted(net.hidden_ids, key=lambda n: imp[n]):
            cand = net.copy(); cand.remove_node(n)
            if retrain_ok(cand, task):
                net = cand; changed = True; break
    while connections and changed is not None:
        changed = False
        for (s, d, w, p) in sorted(net.connections(), key=lambda c: abs(c[2])):
            cand = net.copy(); cand.remove_connection(s, d)
            if retrain_ok(cand, task):
                net = cand; changed = True; break
        if not changed:
            changed = None
    return net


def run(arm, tn, seed):
    t = TASKS[tn]
    rng = np.random.default_rng(seed)
    net = fresh(t.n_inputs, 1, rng)
    st = train_mt(net, {0: t}, rng, window=200, gate=False, scale=0.1)
    h0, c0 = net.n_hidden, net.n_connections
    if arm != "grow_only" and st is not None:
        net = prune(net, t, connections=(arm == "remove_nodes_and_connections"))
    yh, yc = yard(t)
    return dict(mastered=int(score_col(net, t, 0) == 1.0), grown_hidden=h0, grown_connections=c0,
                excess_hidden=net.n_hidden - yh, excess_connections=net.n_connections - yc,
                at_smallest=int(net.n_hidden == yh and net.n_connections == yc), hidden=net.n_hidden, connections=net.n_connections)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); ap.add_argument("--seeds", type=int, default=20); a = ap.parse_args()
    seeds = SEEDS[:a.seeds]
    pred = {"all": (
        [{"measure": f"mastered:{t}", "arm": "remove_nodes", "is": ">=", "value": 1.0, "stat": "min"} for t in TASKS]
        + [{"measure": f"excess_hidden:{t}", "arm": "remove_nodes", "is": "<=", "value": 0.0, "stat": "max"} for t in TASKS]
        + [{"measure": "excess_hidden:same", "arm": "grow_only", "is": ">", "value": 0.0, "stat": "mean"},
           {"measure": "excess_connections:same", "arm": "remove_nodes_and_connections", "is": "<=", "value": 1.0, "stat": "median"},
           {"measure": "mastered:same", "arm": "remove_nodes_and_connections", "is": ">=", "value": 1.0, "stat": "min"}])}
    if not a.dry:
        protocol.register(dict(
            id=EXP, agent="growth",
            question="Grow with the wasteful g000 rule, then remove idle nodes and connections: how close is the result to the smallest known network, with every score kept?",
            hypothesis="Removing a hidden node and re-training briefly keeps mastery whenever the node was surplus, so node removal returns every task to the proven minimum hidden count; connection removal gets within one connection of the minimum.",
            prediction=pred, arms=ARMS, tasks=list(TASKS), representation=REP.key, seeds=seeds,
            budget={"steps": 5000, "retrain_steps_per_trial": 300, "max_hidden": 6, "rate": 0.5},
            command="cd growing_networks/work/growth && python gr007_prune.py",
            script="growing_networks/work/growth/gr007_prune.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["g000-grow-when-stuck"],
            source="Yardstick growing_networks/work/tasks/smallest_networks_summary.json (agent tasks). Removal-by-trial is simple magnitude/ablation pruning (from memory: Han et al. 2015 magnitude pruning)."))
    res = {"arms": {k: {} for k in ARMS}}
    for arm in ARMS:
        for tn in TASKS:
            rr = [run(arm, tn, s) for s in seeds]
            for m in rr[0]:
                res["arms"][arm][f"{m}:{tn}"] = [r[m] for r in rr]
    print(f"{'arm':<30}{'task':<12}{'mast':<6}{'grown h/c (mean)':<18}{'final h':<14}{'excess conn mean':<18}at smallest")
    for arm in ARMS:
        for tn in TASKS:
            r = res["arms"][arm]
            print(f"{arm:<30}{tn:<12}{sum(r['mastered:'+tn]):<6}{np.mean(r['grown_hidden:'+tn]):.2f}/{np.mean(r['grown_connections:'+tn]):<10.1f}{np.bincount(r['hidden:'+tn]).tolist()!s:<14}{np.mean(r['excess_connections:'+tn]):<18.2f}{sum(r['at_smallest:'+tn])}/{len(seeds)}")
    j = protocol.judge(pred, res); print("verdict:", j["verdict"])
    if not a.dry:
        protocol.report(EXP, res); json.dump(res, open("gr007_results.json", "w"))


if __name__ == "__main__":
    main()
