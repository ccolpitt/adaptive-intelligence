"""growprune experiments gp01..gp04 on true-or-false tasks.

  python exp.py gp01            register, run, report (writes results/gp01.json)
  python exp.py gp01 --dry --tag X --seeds 9300 9301 ...   run only, writes results/dry_gp01_X.json
Each experiment's prediction is written below, before it runs.
"""
import argparse, copy, json, sys, time
from pathlib import Path
from gp import *

HERE = Path(__file__).resolve().parent
(HERE / "results").mkdir(exist_ok=True)
YARD = json.load(open(ROOT / "growing_networks/work/tasks/smallest_networks_summary.json"))["n"]
ALL9 = {"and": tasks.AND, "or": tasks.OR, "same": tasks.SAME, "different": tasks.DIFFERENT,
        "and_then_or": tasks.AND_THEN_OR, "or_then_and": tasks.OR_THEN_AND,
        "same_ab": SAME_AB, "same_bc": SAME_BC, "parity3": PARITY3}
SIX = {k: ALL9[k] for k in ("same", "different", "same_ab", "same_bc", "parity3", "and_then_or")}
FOUR = {k: ALL9[k] for k in ("same", "same_ab", "parity3", "and_then_or")}


def fnum(task):
    return sum((1 << k) for k, (_, out) in enumerate(task.cases) if out[0])


def yard(task):
    r = YARD[str(task.n_inputs)][str(fnum(task))]
    return r["hidden"], r["connections"]


def P_(**kw):
    d = dict(ORIG); d.update(kw); return d


def Q_(**kw):
    d = dict(PRUNE_ORIG); d.update(kw); return d


NONE = dict(what="none", node_order="importance", conn_order="weight", retrain=300, first_only=False)

# ---------------------------------------------------------------- experiment table
EXPS = {}

EXPS["gp01"] = dict(
    seeds=list(range(9100, 9120)), tasks=ALL9,
    question="Does the grow-then-remove policy of finding C2 still reach the proven smallest network on every run, on random starts not used before, with the present code?",
    hypothesis="C2 (gr005, gr007) said a new neuron lined up with the remaining error gives exactly one hidden neuron, and growing freely then removing neurons and connections one at a time, keeping a removal if 300 more training steps still master the task, reaches the smallest known network on 180 of 180 runs. With the present code and new seeds both the lined-up start and the random-start rule should still do so.",
    arms={"aligned_start_then_remove": (P_(), Q_()), "random_start_then_remove": (ORIG_RANDOM, Q_())},
    prediction={"all": [{"measure": f"at_smallest:{t}", "arm": a, "is": ">=", "value": 1.0, "stat": "min"}
                        for t in ALL9 for a in ("aligned_start_then_remove", "random_start_then_remove")] +
               [{"measure": f"learned:{t}", "arm": a, "is": ">=", "value": 1.0, "stat": "min"}
                for t in ALL9 for a in ("aligned_start_then_remove", "random_start_then_remove")]},
    budget={"max_steps": 5000, "retrain_steps_per_trial": 300, "max_hidden": 6})

START_ARMS = {
    "aligned_24_candidates": P_(start="aligned", ncand=24),
    "aligned_1_candidate": P_(start="aligned", ncand=1),
    "aligned_4_candidates": P_(start="aligned", ncand=4),
    "aligned_96_candidates": P_(start="aligned", ncand=96),
    "random_scale_0.3": P_(start="random", scale=0.3),
    "random_scale_0.1": P_(start="random", scale=0.1),
    "random_scale_0.01": P_(start="random", scale=0.01),
    "copy_of_existing_plus_noise": P_(start="copy", scale=0.05),
    "random_in_zero_out": P_(start="zero_out"),
}
EXPS["gp02"] = dict(
    seeds=list(range(9200, 9212)), tasks=SIX,
    question="How should a new neuron be started: lined up with the remaining error (with 1, 4, 24 or 96 candidates), random weights, small random weights, a copy of an existing neuron, or zero weights going out?",
    hypothesis="A random small neuron is nearly uncorrelated with an equality task's error, so it sits on a flat saddle (finding C2, gr005): it should need more steps and more neurons than a lined-up neuron. One candidate is a random draw and should behave like a random start; 4 or more candidates should already give one neuron. A neuron with zero weights going out starts with no pull on the error and should be slowest.",
    arms={k: (v, NONE) for k, v in START_ARMS.items()},
    prediction={"all": [
        {"measure": "learned:same", "arm": "aligned_24_candidates", "is": ">=", "value": 1.0, "stat": "min"},
        {"measure": "hidden:same", "arm": "aligned_24_candidates", "is": "<=", "value": 1.0, "stat": "max"},
        {"measure": "hidden:same", "arm": "random_scale_0.1", "is": ">", "than_arm": "aligned_24_candidates", "times": 1.0, "stat": "mean"},
        {"measure": "hidden:same", "arm": "aligned_4_candidates", "is": "<=", "value": 1.0, "stat": "median"},
        {"measure": "steps:same", "arm": "random_in_zero_out", "is": ">", "than_arm": "aligned_24_candidates", "times": 1.0},
    ]},
    budget={"max_steps": 5000, "max_hidden": 6, "window": 100, "gate": True})

WHEN_ARMS = {
    "wait_25_steps": P_(window=25), "wait_50_steps": P_(window=50), "wait_100_steps": P_(window=100),
    "wait_200_steps": P_(window=200), "wait_500_steps": P_(window=500), "wait_1000_steps": P_(window=1000),
    "add_2_at_once_aligned": P_(n_add=2), "add_3_at_once_aligned": P_(n_add=3),
    "random_0.1_add_1": P_(start="random", scale=0.1), "random_0.1_add_3_at_once": P_(start="random", scale=0.1, n_add=3),
}
EXPS["gp03"] = dict(
    seeds=list(range(9300, 9312)), tasks=SIX,
    question="How long should learning wait before deciding it has stalled, and should one neuron or several be added at a time?",
    hypothesis="A short wait (25 steps) mistakes slow progress for a stall and adds neurons that are not needed; a long wait only costs steps. Adding three neurons at once ends with more neurons than needed on tasks that need one.",
    arms={k: (v, NONE) for k, v in WHEN_ARMS.items()},
    prediction={"all": [
        {"measure": "hidden:same", "arm": "wait_25_steps", "is": ">", "than_arm": "wait_200_steps", "times": 1.0, "stat": "mean"},
        {"measure": "steps:same", "arm": "wait_1000_steps", "is": ">", "than_arm": "wait_100_steps", "times": 1.0},
        {"measure": "hidden:same", "arm": "add_3_at_once_aligned", "is": ">=", "value": 2.0, "stat": "median"},
        {"measure": "learned:parity3", "arm": "wait_200_steps", "is": ">=", "value": 1.0, "stat": "min"},
        {"measure": "hidden:same", "arm": "wait_500_steps", "is": "<=", "value": 1.0, "stat": "max"},
    ]},
    budget={"max_steps": 5000, "max_hidden": 6})

REMOVE_ARMS = {
    "remove_nothing": NONE,
    "neurons_by_importance_retrain300": Q_(what="nodes", node_order="importance"),
    "neurons_by_importance_no_retrain": Q_(what="nodes", node_order="importance", retrain=0),
    "neurons_by_smallest_outgoing_retrain300": Q_(what="nodes", node_order="out"),
    "neurons_by_smallest_outgoing_no_retrain": Q_(what="nodes", node_order="out", retrain=0),
    "neurons_by_least_active_retrain300": Q_(what="nodes", node_order="active"),
    "neurons_by_least_active_no_retrain": Q_(what="nodes", node_order="active", retrain=0),
    "neurons_try_each_in_turn_retrain300": Q_(what="nodes", node_order="each"),
    "neurons_only_try_the_first_candidate": Q_(what="nodes", node_order="importance", first_only=True),
    "neurons_then_connections_by_weight_retrain300": Q_(),
    "neurons_then_connections_by_weight_no_retrain": Q_(retrain=0),
    "neurons_then_connections_by_least_active_retrain300": Q_(conn_order="active"),
    "neurons_then_connections_try_each_retrain300": Q_(conn_order="each"),
    "connections_only_by_weight_retrain300": Q_(what="conns"),
}
EXPS["gp04"] = dict(
    seeds=list(range(9400, 9412)), tasks=FOUR, base=ORIG_RANDOM,
    question="What should be removed after growing, and by what test: neurons or connections, ordered by usefulness, smallest outgoing strength, or least activity, with or without a short retraining before the test?",
    hypothesis="Every ordering finds the surplus neurons when each removal is tested (the test, not the order, decides), so all neuron orderings reach the smallest hidden count; the order changes only how many trials are spent. Testing without retraining removes less than testing after 300 retraining steps. Removing connections after neurons reaches the smallest connection count only with the retraining test.",
    arms={k: (ORIG_RANDOM, v) for k, v in REMOVE_ARMS.items()},
    prediction={"all": [
        {"measure": "excess_hidden:same", "arm": "neurons_by_importance_retrain300", "is": "<=", "value": 0.0, "stat": "max"},
        {"measure": "excess_hidden:same", "arm": "neurons_by_smallest_outgoing_retrain300", "is": "<=", "value": 0.0, "stat": "max"},
        {"measure": "excess_hidden:same", "arm": "neurons_by_least_active_retrain300", "is": "<=", "value": 0.0, "stat": "max"},
        {"measure": "excess_hidden:same", "arm": "neurons_try_each_in_turn_retrain300", "is": "<=", "value": 0.0, "stat": "max"},
        {"measure": "excess_hidden:same", "arm": "neurons_by_importance_no_retrain", "is": ">", "than_arm": "neurons_by_importance_retrain300", "times": 1.0, "stat": "mean"},
        {"measure": "excess_conn:same", "arm": "neurons_then_connections_by_weight_retrain300", "is": "<=", "value": 0.0, "stat": "max"},
        {"measure": "learned:parity3", "arm": "neurons_then_connections_by_weight_retrain300", "is": ">=", "value": 1.0, "stat": "min"},
    ]},
    budget={"max_steps": 5000, "retrain_steps_per_trial": 300, "grown_with": "random start scale 0.1, wait 200, no gate (over-grows)"})



CHEAP_P = P_(start="aligned", ncand=4, window=50)
CHEAP_Q = Q_(what="both", node_order="importance", conn_order="weight", retrain=300, conn_retrain=0, first_only=False)
EXPS["gp10"] = dict(
    seeds=list(range(9900, 9912)), tasks=ALL9,
    question="Does the cheaper policy (lined-up neuron from 4 candidates, wait 50 steps, neurons removed by trial with 300 retraining steps, connections removed by trial with no retraining) still reach the proven smallest network on every run of the nine two- and three-input tasks, and how much less compute does it spend than the original policy?",
    hypothesis="Neuron removal needs the retraining test (gp04) but connection removal on an already-pruned network does not, so the cheap policy reaches the smallest network on every run at a small fraction of the original compute. A shorter wait is safe because the lined-up neuron fixes the error within about 5 steps (gp03).",
    arms={"original_policy": (P_(), Q_()), "cheap_policy": (CHEAP_P, CHEAP_Q)},
    prediction={"all": [{"measure": f"at_smallest:{t}", "arm": "cheap_policy", "is": ">=", "value": 1.0, "stat": "min"} for t in ALL9] +
               [{"measure": f"learned:{t}", "arm": "cheap_policy", "is": ">=", "value": 1.0, "stat": "min"} for t in ALL9] +
               [{"measure": "compute:parity3", "arm": "cheap_policy", "is": "<", "than_arm": "original_policy", "times": 0.5}]},
    budget={"max_steps": 5000, "retrain_steps_per_trial": 300, "max_hidden": 6})


def execute(eid, seeds, tag=None):
    S = EXPS[eid]
    res = {"arms": {a: {} for a in S["arms"]}}
    base = S.get("base")
    for tn, t in S["tasks"].items():
        yh, yc = yard(t)
        cache = {}
        for arm, (P, Q) in S["arms"].items():
            rows = []
            for sd in seeds:
                if base is not None:      # same grown network for every removal arm
                    if sd not in cache:
                        rng = np.random.default_rng(sd)
                        net, st = grow(t, rng, base)
                        m, a = net.compute()
                        cache[sd] = (net, st, m + a)
                    net0, st, gc = cache[sd]
                    net = net0.copy(); net.track_work = True
                    if Q["what"] != "none" and st is not None:
                        net, spent = prune(net, t, Q)
                    else:
                        spent = 0
                    r = dict(steps=st, grown_hidden=net0.n_hidden, grown_conn=net0.n_connections, grow_compute=gc,
                             prune_compute=spent, hidden=net.n_hidden, conn=net.n_connections,
                             learned=int(st is not None and mastered(net, t)))
                else:
                    r = run(t, sd, P, Q, max_steps=S["budget"]["max_steps"])
                r["compute"] = r["grow_compute"] + r["prune_compute"]
                r["excess_hidden"] = r["hidden"] - yh
                r["excess_conn"] = r["conn"] - yc
                r["at_smallest"] = int(r["learned"] and r["hidden"] == yh and r["conn"] == yc)
                rows.append(r)
            for m in rows[0]:
                res["arms"][arm][f"{m}:{tn}"] = [r[m] for r in rows]
        print(tn, "done", time.strftime("%H:%M:%S"), flush=True)
    return res


def summary(eid, res, seeds):
    S = EXPS[eid]; lines = []
    for tn in S["tasks"]:
        for arm in S["arms"]:
            r = res["arms"][arm]
            st = sorted(x for x in r[f"steps:{tn}"] if x is not None)
            lines.append(f"{tn:<12}{arm:<52} learned {sum(r['learned:'+tn])}/{len(seeds)} hidden {np.bincount(r['hidden:'+tn]).tolist()} "
                         f"excessConn mean {np.mean(r['excess_conn:'+tn]):.2f} atSmallest {sum(r['at_smallest:'+tn])} "
                         f"med steps {st[len(st)//2] if st else None} med compute {int(np.median(r['compute:'+tn]))}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eid"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--tag", default="x")
    ap.add_argument("--seeds", type=int, nargs="*")
    a = ap.parse_args()
    S = EXPS[a.eid]
    seeds = a.seeds or S["seeds"]
    cmd = f"cd growing_networks/work/growprune && python exp.py {a.eid}"
    if not a.dry:
        protocol.register(dict(
            id=a.eid, agent="growprune", question=S["question"], hypothesis=S["hypothesis"], prediction=S["prediction"],
            arms={k: json.dumps({"grow": v[0], "remove": v[1]}) for k, v in S["arms"].items()},
            tasks=list(S["tasks"]), representation=REP.key, seeds=seeds, budget=S["budget"], command=cmd,
            script="growing_networks/work/growprune/exp.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["g000-grow-when-stuck", "gr005-aligned-new-node", "gr007-grow-then-remove"],
            source="Findings C2; Fahlman and Lebiere 1990 (candidate neurons); Han et al. 2015 (magnitude pruning), both from memory."))
    t0 = time.time()
    res = execute(a.eid, seeds)
    print(summary(a.eid, res, seeds))
    j = protocol.judge(S["prediction"], res); print("verdict:", j["verdict"], "minutes", round((time.time() - t0) / 60, 1))
    out = HERE / "results" / (f"dry_{a.eid}_{a.tag}.json" if a.dry else f"{a.eid}.json")
    json.dump(res, open(out, "w"))
    if not a.dry:
        protocol.report(a.eid, res)
        protocol.post("growprune", "finding", f"{a.eid}: verdict {j['verdict']}. See growing_networks/records/experiments.jsonl and swarm/agents/growprune/handoff.md.", stream="growing networks", refs=[a.eid])


if __name__ == "__main__":
    main()
