"""gr010: gr001 left 'slow' unsolved at lower learning rates. Measure windows in learning time (steps x rate)?"""
import argparse, json
import numpy as np
from lib import *

EXP = "gr010-detectors-across-rates"
SEEDS = list(range(800, 820))
RATES = (0.5, 0.2, 0.1)
SCEN = [("and", 0), ("or", 0), ("and", 1), ("same", 0), ("different", 0), ("same", 1), ("different", 1)]
DESC = {
    "fixed": "error fell <1% over 100 steps AND gradient norm not > 1.05x its value 50 steps ago (gr001 rule B)",
    "scaled": "error fell <1% over 50/rate steps AND gradient norm not > 1.05x its value 25/rate steps ago (windows in learning time)",
}


def run(task, h, rate, seed, det):
    rng = np.random.default_rng(seed)
    net = make_net(task, rng, h, scale=0.1)
    x, y = REP.inputs(task), REP.targets(task)
    W = 100 if det == "fixed" else int(round(50 / rate))
    H = W // 2
    errs, gns = [], []
    for step in range(1, int(500 / rate) + 1):
        e, g = grad_norm(net, x, y)
        errs.append(e); gns.append(g)
        net.gradient_step(x, y, rate)
        if evaluator.score(net, task, REP)["mastered"]:
            return 0
        if step > W and step % 10 == 0 and errs[-1] > 0.99 * errs[-W]:
            esc = gns[-1] > 1e-8 and gns[-1] > 1.05 * gns[-H - 1]
            if not esc:
                return 1
    return 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    pred = {"all": (
        [{"measure": f"fired:same_h1_r{r}", "arm": "scaled", "is": "<=", "value": 0.1, "stat": "mean"} for r in RATES]
        + [{"measure": f"fired:same_h0_r{r}", "arm": "scaled", "is": ">=", "value": 0.95, "stat": "mean"} for r in RATES]
        + [{"measure": f"fired:and_h0_r{r}", "arm": "scaled", "is": "<=", "value": 0.05, "stat": "mean"} for r in RATES]
        + [{"measure": "fired:same_h1_r0.1", "arm": "fixed", "is": ">=", "value": 0.3, "stat": "mean"}])}
    if not a.dry and EXP not in protocol.experiments():
        protocol.register(dict(
            id=EXP, agent="growth",
            question="Does measuring the stall windows in learning time (steps x rate) make the full-versus-slow detector hold at lower learning rates?",
            hypothesis="At low rates, a saddle escape takes more steps, so fixed windows of 100 steps fire early (gr001: 50% false adds at rate 0.1). Windows proportional to 1/rate should remove the false adds without missing real full networks.",
            prediction=pred, arms=DESC, tasks=sorted({t for t, _ in SCEN}), representation=REP.key, seeds=SEEDS,
            budget={"steps": "500/rate", "rates": list(RATES)},
            command="cd growing_networks/work/growth && python gr010_detector_rates.py",
            script="growing_networks/work/growth/gr010_detector_rates.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gr001-stall-detectors"]))
    res = {"arms": {d: {} for d in DESC}}
    for d in DESC:
        for t, h in SCEN:
            for r in RATES:
                res["arms"][d][f"fired:{t}_h{h}_r{r}"] = [run(tasks.BY_NAME[t], h, r, s, d) for s in SEEDS]
    print(f"{'scenario':<20}{'full?':<7}" + "".join(f"{d:<8}" for d in DESC))
    for t, h in SCEN:
        for r in RATES:
            k = f"fired:{t}_h{h}_r{r}"
            print(f"{t+'_h'+str(h)+'_r'+str(r):<20}{str(h < NEED[t]):<7}" + "".join(f"{np.mean(res['arms'][d][k]):<8.2f}" for d in DESC))
    j = protocol.judge(pred, res); print("verdict:", j["verdict"])
    if not a.dry:
        protocol.report(EXP, res); json.dump(res, open("gr010_results.json", "w"))


if __name__ == "__main__":
    main()
