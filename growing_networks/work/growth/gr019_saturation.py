"""gr019: gr018 found that 62% of runs of random three-input functions that need one hidden node are not mastered
alone (6 nodes, error stuck). Is it the saturation seen with four-input parity, and does weakening connections fix it?"""
import argparse, json, time
import numpy as np
from share import *

EXP = "gr019-saturation-random-functions"
SEEDS = list(range(1700, 1710))
YARD = json.load(open(ROOT / "growing_networks/work/tasks/smallest_networks_summary.json"))["n"]["3"]
ONE_NODE = sorted(int(k) for k, v in YARD.items() if v["hidden"] == 1)
FUNCS = [int(x) for x in np.random.default_rng(19).choice(ONE_NODE, 12, replace=False)]
ARMS = {"base": "one function alone, round-two trainer, rate 0.5, 24 candidates",
        "decay": "as base with every connection weakened by 0.3% per step",
        "slow": "as base with rate 0.2 (windows scaled to learning time)"}
KW = {"base": dict(), "decay": dict(decay=3e-3), "slow": dict(rate=0.2, window=250)}


def run(arm, num, seed):
    f = tasks.boolean_function(3, num)
    rng = np.random.default_rng(seed)
    net = fresh(3, 1, rng)
    st = train(net, {0: f}, rng, max_steps=6000, **KW[arm])
    return dict(mastered=int(st is not None), steps=st if st is not None else 6000, hidden=net.n_hidden)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    pred = {"all": [
        {"measure": "mastered", "arm": "base", "is": "<", "value": 0.7, "stat": "mean"},
        {"measure": "mastered", "arm": "decay", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "hidden", "arm": "decay", "is": "<=", "value": 1.5, "stat": "mean"},
        {"measure": "mastered", "arm": "slow", "is": ">", "than_arm": "base", "stat": "mean"},
    ]}
    if not a.dry:
        protocol.register(dict(
            id=EXP, agent="growth",
            question="Why are most random one-node three-input functions not mastered alone, and does weakening connections slightly each step (or a lower rate) fix it without adding nodes?",
            hypothesis="The failure is saturation (one question wrong, output flat), the same as four-input parity. Weakening every connection by 0.3% per step masters at least 90% with at most 1.5 hidden nodes on average; the base trainer masters under 70%; a lower rate helps but less than decay is not claimed, only that it beats base.",
            prediction=pred, arms=ARMS, tasks=[f"function_{n}" for n in FUNCS], representation=REP.key, seeds=SEEDS,
            budget={"steps": 6000, "max_hidden": 6, "functions": FUNCS},
            command="cd growing_networks/work/growth && python gr019_saturation.py", script="growing_networks/work/growth/gr019_saturation.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gr018-fifth-skill", "gr015-four-inputs"]))
    res = {"arms": {k: {"mastered": [], "steps": [], "hidden": []} for k in ARMS}}
    per = {}
    for arm in ARMS:
        t0 = time.time()
        for num in FUNCS:
            rr = [run(arm, num, s) for s in SEEDS]
            per[f"{arm}|{num}"] = {m: float(np.mean([r[m] for r in rr])) for m in ("mastered", "steps", "hidden")}
            for m in ("mastered", "steps", "hidden"):
                res["arms"][arm][m] += [r[m] for r in rr]
        r = res["arms"][arm]
        print(f"{arm:6s} mastered {np.mean(r['mastered']):.2f} hidden {np.bincount(r['hidden']).tolist()} median steps {np.median(r['steps']):.0f}  {time.time()-t0:.0f}s", flush=True)
    for k, v in per.items():
        print(k, {m: round(x, 2) for m, x in v.items()})
    j = protocol.judge(pred, res); print("verdict:", j["verdict"])
    if not a.dry:
        protocol.report(EXP, res); json.dump(dict(res=res, per=per, funcs=FUNCS), open("gr019_results.json", "w"))


if __name__ == "__main__":
    main()
