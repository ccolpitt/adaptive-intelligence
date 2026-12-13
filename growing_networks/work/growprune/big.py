"""gp05: larger true-or-false tasks (four inputs, and small-number sums and comparisons written in binary).
Original policy, the gr007 random-start policy, the cheap policy suggested by gp02-gp04, and fixed-size networks.

  python big.py            register, run, report (results/gp05.json)
  python big.py --dry --tag X --seeds ...   (the 10-minute check: writes results/dry_gp05_X.json)
"""
import argparse, json, time
from pathlib import Path
from gp import *
from exp import P_, Q_, NONE

HERE = Path(__file__).resolve().parent
EID = "gp05"
SEEDS = list(range(9500, 9510))
MAXS = 2500
T4 = {
    "parity4": boolean_task("parity4", 4, lambda a, b, c, d: (a + b + c + d) % 2 == 1, "odd number of trues"),
    "two_pairs_equal": boolean_task("two_pairs_equal", 4, lambda a, b, c, d: a == b and c == d, "a=b and c=d"),
    "and_or_four": boolean_task("and_or_four", 4, lambda a, b, c, d: (a and b) or (c and d)),
    "majority4": boolean_task("majority4", 4, lambda a, b, c, d: a + b + c + d >= 3, "at least three true"),
    # two-bit numbers x = 2a+b, y = 2c+d
    "compare_2bit_x_ge_y": boolean_task("compare_2bit_x_ge_y", 4, lambda a, b, c, d: 2 * a + b >= 2 * c + d, "2-bit number x at least y"),
    "sum_2bit_high_bit": boolean_task("sum_2bit_high_bit", 4, lambda a, b, c, d: ((2 * a + b) + (2 * c + d)) >= 2 and ((2 * a + b) + (2 * c + d)) % 4 >= 2, "bit 1 of x+y"),
}
CHEAP_P = P_(start="aligned", ncand=4, window=50)
CHEAP_Q = Q_(what="both", node_order="importance", conn_order="weight", retrain=300, conn_retrain=0, first_only=False)
ARMS = {"original_policy": (P_(), Q_()), "random_start_gr007_policy": (ORIG_RANDOM, Q_()), "cheap_policy": (CHEAP_P, CHEAP_Q)}
for h in range(0, 5):
    ARMS[f"fixed_{h}_hidden"] = ("fixed", h)

PRED = {"all": (
    [{"measure": f"learned:{t}", "arm": "original_policy", "is": ">=", "value": 0.9, "stat": "mean"} for t in T4] +
    [{"measure": f"learned:{t}", "arm": "cheap_policy", "is": ">=", "value": 0.9, "stat": "mean"} for t in T4] +
    [{"measure": "hidden:parity4", "arm": "original_policy", "is": "<=", "value": 3.0, "stat": "median"},
     {"measure": "compute:parity4", "arm": "cheap_policy", "is": "<", "than_arm": "original_policy", "times": 1.0}])}


def run_fixed(task, seed, h):
    rng = np.random.default_rng(seed)
    net = fresh(task.n_inputs, 1, rng)
    x, y = REP.inputs(task), REP.targets(task)
    for _ in range(h):
        add_neuron(net, x, y, rng, dict(start="random", scale=0.3, ncand=1), task)
    net.track_work = True
    P = dict(ORIG, max_hidden=h)
    net, st = grow(task, rng, P, max_steps=MAXS, net=net)
    m, a = net.compute()
    return dict(steps=st, hidden=net.n_hidden, conn=net.n_connections, grow_compute=m + a, prune_compute=0, learned=int(st is not None))


def execute(seeds):
    res = {"arms": {a: {} for a in ARMS}}
    for tn, t in T4.items():
        for arm, spec in ARMS.items():
            if spec[0] == "fixed":
                rows = [run_fixed(t, s, spec[1]) for s in seeds]
            else:
                rows = [run(t, s, spec[0], spec[1], max_steps=MAXS) for s in seeds]
            for r in rows:
                r["compute"] = r["grow_compute"] + r["prune_compute"]
            for m in rows[0]:
                res["arms"][arm][f"{m}:{tn}"] = [r[m] for r in rows]
            r = res["arms"][arm]
            st = sorted(x for x in r[f"steps:{tn}"] if x is not None)
            print(f"{tn:<22}{arm:<28} learned {sum(r['learned:'+tn])}/{len(seeds)} hidden {np.bincount(r['hidden:'+tn]).tolist()} conn median {np.median(r['conn:'+tn])} "
                  f"med steps {st[len(st)//2] if st else None} med compute {int(np.median(r['compute:'+tn]))}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--tag", default="x"); ap.add_argument("--seeds", type=int, nargs="*")
    a = ap.parse_args()
    seeds = a.seeds or SEEDS
    if not a.dry:
        protocol.register(dict(
            id=EID, agent="growprune",
            question="On four-input true-or-false tasks (parity, equal pairs, two-level and-or, majority, and two-bit comparison and sum written in binary), does the grow-then-remove policy still learn the task on every run and end near the smallest fixed network that learns it on at least 8 of 10 runs, and does a cheaper policy built from the earlier results do as well?",
            hypothesis="The lined-up new neuron plus removal by trial generalises beyond three inputs: it learns at least 9 of 10 runs on each task, ends with at most 3 hidden neurons on four-input parity, and a cheaper policy (4 candidates, wait 50 steps, neurons removed with a 300-step retraining test, connections removed with no retraining) costs less compute than the original while learning as often.",
            prediction=PRED, arms={k: json.dumps(v) for k, v in ARMS.items()}, tasks=list(T4), representation=REP.key, seeds=seeds,
            budget={"max_steps": 2500, "retrain_steps_per_trial": 300, "max_hidden": 6},
            command="cd growing_networks/work/growprune && python big.py", script="growing_networks/work/growprune/big.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gp01", "gp02", "gp03", "gp04"]))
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
