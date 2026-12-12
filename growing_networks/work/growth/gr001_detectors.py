"""gr001: can a stall detector tell 'network full' from 'learning slow'?

Scenarios have known truth: full = hidden nodes present < nodes needed.
Each detector is polled every 10 steps from step 100 until the task is
mastered or 1000 steps pass. fired = it ever said 'add a node'.
Arms are detectors. Measures per scenario: fired:<scenario> (0/1 per seed).
"""
import argparse
import numpy as np
from lib import *

EXP = "gr001-stall-detectors"
SEEDS = list(range(20))
RATES = (0.5, 0.1)
SCEN = [(t, h) for t in ("and", "or", "same", "different") for h in (0, 1)]
DETECTORS = {
    "A_flat": "error fell < 1% over last 100 steps (g000 rule, window 100)",
    "B_flat_and_not_escaping": "A, and gradient norm is not growing (norm now <= 1.05 x norm 50 steps ago, or below 1e-8)",
    "C_flat_and_corr": "A, and a candidate new node could correlate >= 0.3 with the remaining error",
    "D_flat_not_escaping_corr": "B and C together",
}


def run(task, h, rate, seed, det):
    rng = np.random.default_rng(seed)
    net = make_net(task, rng, h)
    x, y = REP.inputs(task), REP.targets(task)
    errs, gns = [], []
    for step in range(1, 1001):
        e, g = grad_norm(net, x, y)      # gradient norm measured before the move
        errs.append(e); gns.append(g)
        net.gradient_step(x, y, rate)
        if evaluator.score(net, task, REP)["mastered"]:
            return 0
        if step >= 100 and step % 10 == 0:
            flat = errs[-1] > 0.99 * errs[-100]
            if not flat:
                continue
            esc = gns[-1] > 1e-8 and gns[-1] > 1.05 * gns[-51]
            if det == "A_flat":
                return 1
            if det == "B_flat_and_not_escaping" and not esc:
                return 1
            if det in ("C_flat_and_corr", "D_flat_not_escaping_corr"):
                if det.startswith("D") and esc:
                    continue
                if candidate_correlation(net, x, y, np.random.default_rng(seed + 1000)) >= 0.3:
                    return 1
    return 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    pred = {"all": [
        {"measure": "fired:same_h1_r0.5", "arm": "A_flat", "is": ">=", "value": 0.5, "stat": "mean"},
        {"measure": "fired:same_h1_r0.5", "arm": "B_flat_and_not_escaping", "is": "<=", "value": 0.1, "stat": "mean"},
        {"measure": "fired:same_h0_r0.5", "arm": "B_flat_and_not_escaping", "is": ">=", "value": 0.95, "stat": "mean"},
        {"measure": "fired:different_h0_r0.5", "arm": "B_flat_and_not_escaping", "is": ">=", "value": 0.95, "stat": "mean"},
        {"measure": "fired:and_h0_r0.5", "arm": "B_flat_and_not_escaping", "is": "<=", "value": 0.05, "stat": "mean"},
        {"measure": "fired:or_h0_r0.5", "arm": "B_flat_and_not_escaping", "is": "<=", "value": 0.05, "stat": "mean"},
    ]}
    if not a.dry:
        protocol.register(dict(
            id=EXP, agent="growth",
            question="Which observation separates a full network from a slow learner, so a node is added only when room is the problem?",
            hypothesis="With one hidden node present, 'same' sits on a flat saddle that looks identical to a full network by error alone, "
                       "so the error-flat rule (A) adds needlessly. The saddle's tell is a gradient norm that grows (escape); a full network's gradient stays at or falls to zero. "
                       "So B (flat error and gradient not growing) removes the false adds without missing real full cases.",
            prediction=pred,
            arms=DETECTORS, tasks=[f"{t}" for t, _ in SCEN], representation=REP.key, seeds=SEEDS,
            budget={"steps": 1000, "rates": list(RATES), "hidden_present": [0, 1], "init_scale": 0.1},
            command="cd growing_networks/work/growth && python gr001_detectors.py",
            script="growing_networks/work/growth/gr001_detectors.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            source="Fahlman & Lebiere 1990 (candidate correlation); saddle-escape from deep-linear-network literature (from memory)."))
    res = {"arms": {d: {} for d in DETECTORS}}
    for d in DETECTORS:
        for t, h in SCEN:
            for r in RATES:
                res["arms"][d][f"fired:{t}_h{h}_r{r}"] = [run(tasks.BY_NAME[t], h, r, s, d) for s in SEEDS]
    print(f"{'scenario':<22}{'full?':<7}" + "".join(f"{d[:6]:<8}" for d in DETECTORS))
    for t, h in SCEN:
        for r in RATES:
            k = f"fired:{t}_h{h}_r{r}"
            print(f"{t+'_h'+str(h)+'_r'+str(r):<22}{str(h < NEED[t]):<7}" + "".join(f"{np.mean(res['arms'][d][k]):<8.2f}" for d in DETECTORS))
    j = protocol.judge(pred, res)
    print("verdict:", j["verdict"])
    if not a.dry:
        protocol.report(EXP, res, notes="")
        import json; json.dump(res, open("gr001_results.json", "w"))


if __name__ == "__main__":
    main()
