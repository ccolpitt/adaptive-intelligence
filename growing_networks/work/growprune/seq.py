"""gp07: several tasks taught one after another on one network (one output neuron per task);
does removing after each task damage the earlier tasks, and does the network end smaller?

  python seq.py            register, run, report (results/gp07.json)
  python seq.py --dry --tag X --seeds ...
"""
import argparse, json, time
from pathlib import Path
from gp import *

HERE = Path(__file__).resolve().parent
EID = "gp07"
SEQ = [SAME_AB, SAME_BC, PARITY3]
SEEDS = list(range(9700, 9712))
P = dict(ORIG)
ARMS = {
    "no_removal": "teach each task in turn (newest task only, lined-up neurons, grow when stalled); remove nothing",
    "revisit_no_removal": "control: teach each task in turn but every training step also asks all earlier tasks' questions; remove nothing",
    "remove_after_each_test_newest_only": "after each task, remove neurons then connections by trial; a removal is kept if the NEWEST task is still learned after at most 300 steps of training on the newest task alone",
    "remove_after_each_test_all_tasks": "as above but a removal is kept only if EVERY task taught so far is learned after at most 300 steps of training on all tasks so far",
    "remove_only_at_end_test_all_tasks": "teach all tasks, then remove once, testing every task with training on all tasks",
}


def learned_all(net, active):
    return all(score_col(net, t, k) == 1.0 for k, t in active.items())


def retrain_all(net, active, steps):
    x = REP.inputs(next(iter(active.values())))
    for s in range(steps + 1):
        if learned_all(net, active):
            return True
        if s == steps:
            break
        y = masked_y(net, x, active)
        net.gradient_step(x, y, 0.5)
    return False


def prune_seq(net, test_active, train_active, steps=300):
    """Remove neurons (by silencing importance, over the tested tasks) then connections (weakest first), by trial."""
    spent = 0

    def trial(cand):
        nonlocal spent
        m0, a0 = cand.compute()
        ok = retrain_all(cand, train_active, steps) and learned_all(cand, test_active)
        m1, a1 = cand.compute()
        spent += (m1 - m0) + (a1 - a0)
        return ok

    while True:
        took = False
        imp = {n: 0.0 for n in net.hidden_ids}
        for k, t in test_active.items():
            for n, v in importance(net, t, k).items():
                imp[n] = max(imp[n], v)
        for n in sorted(net.hidden_ids, key=lambda n: imp[n]):
            c = net.copy(); c.track_work = True; c.remove_node(n)
            if trial(c):
                net, took = c, True
                break
        if not took:
            break
    while True:
        took = False
        for (s, d, w, p) in sorted(net.connections(), key=lambda c: abs(c[2])):
            c = net.copy(); c.track_work = True; c.remove_connection(s, d)
            if trial(c):
                net, took = c, True
                break
        if not took:
            break
    return net, spent


def run_one(arm, seed):
    rng = np.random.default_rng(seed)
    net = fresh(3, len(SEQ), rng)
    net.track_work = True
    spent = 0
    steps = []
    for i, t in enumerate(SEQ):
        act = {j: SEQ[j] for j in range(i + 1)} if arm == "revisit_no_removal" else {i: t}
        st = train_mt(net, act, rng, window=P["window"], aligned=True, gate=True, scale=0.1, connect_all=True)
        steps.append(st)
        if st is None:
            break
        done = {j: SEQ[j] for j in range(i + 1)}
        if arm == "remove_after_each_test_newest_only":
            net, sp = prune_seq(net, {i: t}, {i: t}); spent += sp
        elif arm == "remove_after_each_test_all_tasks":
            net, sp = prune_seq(net, done, done); spent += sp
    if arm == "remove_only_at_end_test_all_tasks" and all(s is not None for s in steps):
        done = {j: SEQ[j] for j in range(len(SEQ))}
        net, sp = prune_seq(net, done, done); spent += sp
    m, a = net.compute()
    kept = [score_col(net, SEQ[j], j) for j in range(len(SEQ))]
    return dict(all_taught=int(all(s is not None for s in steps)), kept_min=min(kept), kept_first_task=kept[0],
                all_kept=int(min(kept) == 1.0 and all(s is not None for s in steps)),
                hidden=net.n_hidden, conn=net.n_connections, compute=m + a, removal_compute=spent)


def execute(seeds):
    res = {"arms": {a: {} for a in ARMS}}
    for arm in ARMS:
        rr = [run_one(arm, s) for s in seeds]
        for m in rr[0]:
            res["arms"][arm][m] = [r[m] for r in rr]
        r = res["arms"][arm]
        print(f"{arm:<42} all kept {sum(r['all_kept'])}/{len(seeds)} min kept mean {np.mean(r['kept_min']):.3f} hidden {np.bincount(r['hidden']).tolist()} "
              f"conn median {np.median(r['conn'])} compute median {int(np.median(r['compute']))} removal compute median {int(np.median(r['removal_compute']))}", flush=True)
    return res


PRED = {"all": [
    {"measure": "all_kept", "arm": "no_removal", "is": "<", "value": 0.5, "stat": "mean"},
    {"measure": "all_kept", "arm": "revisit_no_removal", "is": ">=", "value": 0.8, "stat": "mean"},
    {"measure": "all_kept", "arm": "remove_after_each_test_all_tasks", "is": ">=", "value": 1.0, "stat": "min"},
    {"measure": "conn", "arm": "remove_after_each_test_all_tasks", "is": "<", "than_arm": "revisit_no_removal", "times": 1.0},
    {"measure": "all_kept", "arm": "remove_after_each_test_newest_only", "is": "<", "value": 1.0, "stat": "mean"},
]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--tag", default="x"); ap.add_argument("--seeds", type=int, nargs="*")
    a = ap.parse_args()
    seeds = a.seeds or SEEDS
    if not a.dry:
        protocol.register(dict(
            id=EID, agent="growprune",
            question="With three tasks (same_ab, same_bc, parity3) taught one after another on one network, does removing idle parts after each task damage the earlier tasks, and does the network end smaller than without removing?",
            hypothesis="Teaching a task trains only the newest task's output, so earlier tasks survive only if the hidden neurons they use survive. A removal tested on the newest task alone can delete a neuron or connection an earlier task needs (silencing importance is measured only on the tested tasks). A removal tested on every task so far cannot, so it keeps all tasks. Plain newest-only teaching already erodes earlier tasks (gr008), so the fair control for size is revisiting without removal; removal after each task should end with fewer connections than that control.",
            prediction=PRED, arms=ARMS, tasks=[t.name for t in SEQ], representation=REP.key, seeds=seeds,
            budget={"max_steps_per_task": 5000, "retrain_steps_per_trial": 300, "max_hidden": 6},
            command="cd growing_networks/work/growprune && python seq.py", script="growing_networks/work/growprune/seq.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gr008-skill-sequence", "gr007-grow-then-remove"]))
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
