"""gr009: when the network is genuinely full (hidden-node cap), which way of learning keeps most skills?"""
import argparse, json
from ma import *

EXP = "gr009-capped-network"
SEEDS = list(range(700, 720))
SEQ = [SAME_AB, SAME_BC, SAME_AC, PARITY3]
CAPS = [2, 3, 4]
ARMS = {
    "plain": "newest skill only",
    "revisit": "all earlier skills' questions mixed in at every step",
    "protect_freeze": "freeze incoming connections of every hidden node earlier skills depend on, then newest only",
}


def run(arm, cap, seed):
    rng = np.random.default_rng(seed)
    net = fresh(3, len(SEQ), rng)
    for i, t in enumerate(SEQ):
        if arm == "protect_freeze" and i > 0:
            dep = {}
            for j in range(i):
                for n, imp in importance(net, SEQ[j], j).items():
                    dep[n] = max(dep.get(n, 0), imp)
            for n, imp in dep.items():
                if imp > 0:
                    set_plasticity_into(net, n, 0.0)
        active = {j: SEQ[j] for j in range(i + 1)} if arm == "revisit" else {i: t}
        train_mt(net, active, rng, aligned=True, connect_all=True, max_hidden=cap, max_steps=3000)
    ok = [score_col(net, SEQ[j], j) == 1.0 for j in range(len(SEQ))]
    return dict(skills_ok=int(sum(ok)), newest_ok=int(ok[-1]), hidden=net.n_hidden,
                kept_mean=float(np.mean([score_col(net, SEQ[j], j) for j in range(len(SEQ))])))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); ap.add_argument("--seeds", type=int, default=20); a = ap.parse_args()
    seeds = SEEDS[:a.seeds]
    pred = {"all": [
        {"measure": "skills_ok:cap4", "arm": "protect_freeze", "is": ">=", "value": 3.95, "stat": "mean"},
        {"measure": "skills_ok:cap2", "arm": "protect_freeze", "is": "<", "value": 3.5, "stat": "mean"},
        {"measure": "skills_ok:cap2", "arm": "revisit", "is": ">", "than_arm": "protect_freeze", "times": 1.0, "stat": "mean"},
    ]}
    if not a.dry and EXP not in protocol.experiments():
        protocol.register(dict(
            id=EXP, agent="growth",
            question="With a cap on hidden nodes (a full network), how many of four equality/parity skills end up fully mastered under plain, revisit and freeze-protect training?",
            hypothesis="Freezing needs a free node per skill, so when the cap is below what four separate nodes would use, the later skills cannot be learned; revisit can share nodes among skills and so keeps more at a low cap.",
            prediction=pred, arms=ARMS, tasks=[t.name for t in SEQ], representation=REP.key, seeds=seeds,
            budget={"steps_per_skill": 3000, "caps": CAPS, "rate": 0.5},
            command="cd growing_networks/work/growth && python gr009_full_network.py",
            script="growing_networks/work/growth/gr009_full_network.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gr008-skill-sequence"]))
    res = {"arms": {k: {} for k in ARMS}}
    for arm in ARMS:
        for cap in CAPS:
            rr = [run(arm, cap, s) for s in seeds]
            for m in rr[0]:
                res["arms"][arm][f"{m}:cap{cap}"] = [r[m] for r in rr]
            print(f"{arm:<15} cap {cap}: skills fully mastered mean {np.mean([r['skills_ok'] for r in rr]):.2f}/4, newest mastered {sum(r['newest_ok'] for r in rr)}/{len(seeds)}, hidden {np.bincount([r['hidden'] for r in rr]).tolist()}")
    j = protocol.judge(pred, res); print("verdict:", j["verdict"])
    if not a.dry:
        protocol.report(EXP, res); json.dump(res, open("gr009_results.json", "w"))


if __name__ == "__main__":
    main()
