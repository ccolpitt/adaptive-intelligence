"""gr018: carry-over onto a fifth skill. Four skills first (same_ab, same_bc, same_ac, parity3), then one of
eight randomly chosen three-input functions that need one hidden node. What does the fifth cost, in a network
that keeps skills apart, one that shares by freeze-and-read (4 nodes), and one that shares to 3 nodes by rethinking?"""
import argparse, json, time
import numpy as np
from share import *

EXP = "gr018-fifth-skill"
SEEDS = list(range(1600, 1610))
YARD = json.load(open(ROOT / "growing_networks/work/tasks/smallest_networks_summary.json"))["n"]["3"]
ONE_NODE = sorted(int(k) for k, v in YARD.items() if v["hidden"] == 1)
FUNCS = [int(x) for x in np.random.default_rng(5).choice(ONE_NODE, 8, replace=False)]
ARMS = {"scratch": "the fifth function alone on a fresh network",
        "freeze_read": "four skills then the fifth, freeze-and-read, no cap (cap 6)",
        "keep_apart": "four skills then the fifth, keep-apart, no cap (cap 6)",
        "cap_rethink": "four skills in 3 nodes by rethinking when full (cap 3), then the fifth; if it stalls on the full network all five are rethought together"}
MEAS = ["mastered_each", "all_kept", "kept_min", "hidden", "last_examples"]


def run(arm, num, seed):
    f = tasks.boolean_function(3, num)
    if arm == "scratch":
        rng = np.random.default_rng(seed)
        net = fresh(3, 1, rng)
        st = train(net, {0: f}, rng)
        return dict(mastered_each=int(st is not None), all_kept=1, kept_min=1.0, hidden=net.n_hidden, last_examples=examples_of(st, {0: f}))
    r, net = run_sequence(arm, seed, seq=SEQ4 + [f])
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    pred = {"all": [
        {"measure": "last_examples", "arm": "freeze_read", "is": "<", "than_arm": "scratch", "times": 0.8, "stat": "mean"},
        {"measure": "last_examples", "arm": "keep_apart", "is": ">=", "than_arm": "scratch", "times": 0.95, "stat": "mean"},
        {"measure": "hidden", "arm": "cap_rethink", "is": "<=", "value": 3, "stat": "max"},
        {"measure": "mastered_each", "arm": "cap_rethink", "is": ">=", "value": 0.5, "stat": "mean"},
        {"measure": "last_examples", "arm": "cap_rethink", "is": ">", "than_arm": "scratch", "times": 10.0, "stat": "mean"},
        {"measure": "all_kept", "arm": "freeze_read", "is": ">=", "value": 0.99, "stat": "mean"},
    ]}
    if not a.dry:
        protocol.register(dict(
            id=EXP, agent="growth",
            question="After four skills, what does a fifth cost in examples and nodes, in a network that keeps skills apart, one that shares by freeze-and-read, and one squeezed to three nodes by rethinking?",
            hypothesis="Freeze-and-read learns a random fifth function in fewer examples than scratch because some are readable off existing nodes; keep-apart saves nothing; the rethink network keeps three nodes, masters the fifth on at least half the runs, and pays more than ten times scratch.",
            prediction=pred, arms=ARMS, tasks=[t.name for t in SEQ4] + [f"function_{n}" for n in FUNCS], representation=REP.key, seeds=SEEDS,
            budget={"steps_per_skill": 5000, "cap": 3, "rethink_rate": 0.2, "rethink_steps": 12000, "functions": FUNCS},
            command="cd growing_networks/work/growth && python gr018_fifth_skill.py", script="growing_networks/work/growth/gr018_fifth_skill.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gr012-sharing-four-skills", "gr014-carry-over"]))
    res = {"arms": {k: {m: [] for m in MEAS} for k in ARMS}}
    per = {}
    for arm in ARMS:
        t0 = time.time()
        for num in FUNCS:
            rr = [run(arm, num, s) for s in SEEDS]
            per[f"{arm}|{num}"] = {m: float(np.mean([r[m] for r in rr])) for m in MEAS}
            for m in MEAS:
                res["arms"][arm][m] += [r[m] for r in rr]
        r = res["arms"][arm]
        print(f"{arm:12s} mastered {np.mean(r['mastered_each']):.2f} all-kept {np.mean(r['all_kept']):.2f} hidden {np.bincount(r['hidden']).tolist()} fifth-skill examples mean {np.mean(r['last_examples']):.0f} median {np.median(r['last_examples']):.0f}  {time.time()-t0:.0f}s", flush=True)
    for k, v in per.items():
        print(k, {m: round(x, 2) for m, x in v.items()})
    j = protocol.judge(pred, res); print("verdict:", j["verdict"])
    if not a.dry:
        protocol.report(EXP, res); json.dump(dict(res=res, per=per, funcs=FUNCS), open("gr018_results.json", "w"))


if __name__ == "__main__":
    main()
