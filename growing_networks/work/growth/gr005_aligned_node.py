"""gr005: does starting the new node aligned with the remaining error (cascade style) reach one hidden node?"""
import argparse, json
from ma import *

EXP = "gr005-aligned-new-node"
SEEDS = list(range(200, 220))
ALLT = {"same": tasks.SAME, "different": tasks.DIFFERENT, "same_ab": SAME_AB, "same_bc": SAME_BC, "parity3": PARITY3}
ARMS = {
    "random_0.3": "gate rule; new node strengths drawn from N(0,0.3) (best fixed scale from gr004)",
    "aligned": "gate rule; new node's incoming strengths = best of 24 candidates trained 80 steps to correlate with the remaining error; outgoing strengths +-0.1 signed to reduce it",
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    pred = {"all": [{"measure": f"ok:{t}", "arm": "aligned", "is": ">=", "value": 0.9, "stat": "mean"} for t in ALLT] + [
        {"measure": "ok:same_ab", "arm": "aligned", "is": ">", "than_arm": "random_0.3", "times": 1.0, "stat": "mean"}]}
    if not a.dry:
        protocol.register(dict(
            id=EXP, agent="growth",
            question="Does choosing a new node's incoming strengths to line up with the remaining error remove the failures (no escape from the flat start; a second node added) that random starts have?",
            hypothesis="A random small node is nearly uncorrelated with an equality task's error, so the gradient on it is near zero and it sits on a flat saddle; a candidate chosen for correlation starts with a real gradient and escapes, so exactly one node is needed on at least 90% of seeds.",
            prediction=pred, arms=ARMS, tasks=list(ALLT), representation=REP.key, seeds=SEEDS,
            budget={"steps": 3000, "max_hidden": 6, "rate": 0.5, "candidates": 24, "candidate_steps": 80},
            command="cd growing_networks/work/growth && python gr005_aligned_node.py",
            script="growing_networks/work/growth/gr005_aligned_node.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gr004-new-node-init-scale"],
            source="Fahlman & Lebiere 1990, cascade-correlation candidate training (from memory)."))
    res = {"arms": {k: {} for k in ARMS}}
    for arm in ARMS:
        for tn, t in ALLT.items():
            r = []
            for seed in SEEDS:
                rng = np.random.default_rng(seed); net = fresh(t.n_inputs, 1, rng)
                st = train_mt(net, {0: t}, rng, max_steps=3000, aligned=(arm == "aligned"))
                r.append((st, net.n_hidden))
            A = res["arms"][arm]
            A[f"steps_to_mastery:{tn}"] = [x[0] for x in r]
            A[f"hidden:{tn}"] = [x[1] for x in r]
            A[f"ok:{tn}"] = [int(x[0] is not None and x[1] == 1) for x in r]
            ok = sorted(x[0] for x in r if x[0] is not None)
            print(f"{arm:<11} {tn:<10} ok {sum(A['ok:'+tn])}/20 hidden {np.bincount(A['hidden:'+tn]).tolist()} median steps {ok[len(ok)//2] if ok else None}")
    j = protocol.judge(pred, res); print("verdict:", j["verdict"])
    if not a.dry:
        protocol.report(EXP, res); json.dump(res, open("gr005_results.json", "w"))


if __name__ == "__main__":
    main()
