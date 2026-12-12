"""gr004: how large should a new node's starting strengths be? Fresh seeds 100-119."""
import argparse, json
from ma import *
EXP = "gr004-new-node-init-scale"
SEEDS = list(range(100, 120))
SCALES = [0.1, 0.3, 1.0]
TASKS2 = {"same": tasks.SAME, "different": tasks.DIFFERENT}
TASKS3 = {"same_ab": SAME_AB, "same_bc": SAME_BC, "parity3": PARITY3}
ALLT = {**TASKS2, **TASKS3}
NEEDS = {"same": 1, "different": 1, "same_ab": 1, "same_bc": 1, "parity3": 1}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    pred = {"all": [
        {"measure": "ok:same_ab", "arm": "scale_0.3", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "ok:same_bc", "arm": "scale_0.3", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "ok:parity3", "arm": "scale_0.3", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "ok:same", "arm": "scale_0.3", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "ok:different", "arm": "scale_0.3", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "ok:same_ab", "arm": "scale_1.0", "is": "<", "value": 0.9, "stat": "mean"},
    ]}
    arms = {f"scale_{s}": f"new node's strengths drawn from N(0,{s}); gate rule (window 100, wait while gradient grows)" for s in SCALES}
    if not a.dry:
        protocol.register(dict(
            id=EXP, agent="growth",
            question="What starting size for a new node's strengths gives exactly one hidden node and mastery, for 2- and 3-input tasks?",
            hypothesis="Too small starts sit on a flat saddle; too large saturate tanh (more so with more inputs). In exploratory runs on seeds 0-19, 1.0 failed 20% on 3-input tasks and 0.3 did not. Confirm on fresh seeds.",
            prediction=pred, arms=arms, tasks=list(ALLT), representation=REP.key, seeds=SEEDS,
            budget={"steps": 3000, "max_hidden": 6, "rate": 0.5},
            command="cd growing_networks/work/growth && python gr004_init_scale.py",
            script="growing_networks/work/growth/gr004_init_scale.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gr002-reach-smallest"]))
    res = {"arms": {k: {} for k in arms}}
    for s in SCALES:
        for tn, t in ALLT.items():
            r = []
            for seed in SEEDS:
                rng = np.random.default_rng(seed); net = fresh(t.n_inputs, 1, rng)
                st = train_mt(net, {0: t}, rng, max_steps=3000, scale=s)
                r.append((st, net.n_hidden))
            A = res["arms"][f"scale_{s}"]
            A[f"steps_to_mastery:{tn}"] = [x[0] for x in r]
            A[f"hidden:{tn}"] = [x[1] for x in r]
            A[f"ok:{tn}"] = [int(x[0] is not None and x[1] == NEEDS[tn]) for x in r]
            st_ok = sorted(x[0] for x in r if x[0] is not None)
            print(f"scale {s:<4} {tn:<10} ok {sum(A['ok:'+tn])}/20  hidden {np.bincount(A['hidden:'+tn]).tolist()} median steps {st_ok[len(st_ok)//2] if st_ok else None}")
    j = protocol.judge(pred, res); print("verdict:", j["verdict"])
    if not a.dry:
        protocol.report(EXP, res); json.dump(res, open("gr004_results.json", "w"))

if __name__ == "__main__":
    main()
