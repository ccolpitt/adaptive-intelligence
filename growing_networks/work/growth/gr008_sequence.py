"""gr008: five skills in a row on one network (3 inputs, 5 outputs, one per skill)."""
import argparse, json
from ma import *

EXP = "gr008-skill-sequence"
SEEDS = list(range(600, 620))
SEQ = [SAME_AB, SAME_BC, SAME_AC, PARITY3, AND_OR]
ARMS = {
    "plain": "train the newest skill only; gate+aligned grow rule when stalled",
    "revisit": "every step also asks all earlier skills' questions; same grow rule",
    "protect_freeze": "before each new skill: freeze (plasticity 0) the incoming connections and bias of every hidden node whose silencing lowers any earlier skill; then newest only; same grow rule",
    "grow_frozen": "before each new skill: freeze every hidden node; add one aligned node at once; newest only; grow rule if still stalled",
}


def run(arm, seed):
    rng = np.random.default_rng(seed)
    net = fresh(3, len(SEQ), rng)
    kept, examples, steps_l = [], 0, []
    for i, t in enumerate(SEQ):
        if arm == "protect_freeze" and i > 0:
            dep = {}
            for j in range(i):
                for n, imp in importance(net, SEQ[j], j).items():
                    dep[n] = max(dep.get(n, 0), imp)
            for n, imp in dep.items():
                if imp > 0:
                    set_plasticity_into(net, n, 0.0)
        if arm == "grow_frozen" and i > 0:
            for n in net.hidden_ids:
                set_plasticity_into(net, n, 0.0)
            add_aligned_node(net, REP.inputs(t), masked_y(net, REP.inputs(t), {i: t}), rng, connect_all=True)
        active = {j: SEQ[j] for j in range(i + 1)} if arm == "revisit" else {i: t}
        st = train_mt(net, active, rng, aligned=True, connect_all=True)
        examples += (st or 5000) * len(t.cases) * len(active)
        steps_l.append(st)
        kept.append([score_col(net, SEQ[j], j) for j in range(len(SEQ))])
    final = kept[-1]
    return dict(mastered_all=int(all(s is not None for s in steps_l)), final_kept_mean=float(np.mean(final)),
                final_kept_min=float(np.min(final)), hidden=net.n_hidden, connections=net.n_connections,
                examples=examples, kept_matrix=kept)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); ap.add_argument("--seeds", type=int, default=20); a = ap.parse_args()
    seeds = SEEDS[:a.seeds]
    pred = {"all": [
        {"measure": "final_kept_mean", "arm": "plain", "is": "<", "value": 0.95, "stat": "mean"},
        {"measure": "final_kept_mean", "arm": "revisit", "is": ">=", "value": 0.99, "stat": "mean"},
        {"measure": "final_kept_mean", "arm": "protect_freeze", "is": ">=", "value": 0.99, "stat": "mean"},
        {"measure": "final_kept_mean", "arm": "grow_frozen", "is": ">=", "value": 0.99, "stat": "mean"},
        {"measure": "mastered_all", "arm": "protect_freeze", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "mastered_all", "arm": "grow_frozen", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "examples", "arm": "protect_freeze", "is": "<", "than_arm": "revisit", "times": 0.5},
        {"measure": "hidden", "arm": "grow_frozen", "is": "<=", "value": 5, "stat": "max"},
    ]}
    if not a.dry:
        protocol.register(dict(
            id=EXP, agent="growth",
            question="Over a sequence of five skills on one network, which way of learning the next skill keeps the old ones, and what does each cost in examples and size?",
            hypothesis="Plain training erodes earlier skills as more nodes are shared. Revisit, freezing what old skills depend on, and growing a new node with the rest frozen all keep them; revisit costs the most examples; grow-frozen costs the most nodes.",
            prediction=pred, arms=ARMS, tasks=[t.name for t in SEQ], representation=REP.key, seeds=seeds,
            budget={"steps_per_skill": 5000, "max_hidden": 6, "rate": 0.5},
            command="cd growing_networks/work/growth && python gr008_sequence.py",
            script="growing_networks/work/growth/gr008_sequence.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gr003-second-skill", "gr006-transfer"]))
    res = {"arms": {k: {} for k in ARMS}}
    for arm in ARMS:
        rr = [run(arm, s) for s in seeds]
        for m in ("mastered_all", "final_kept_mean", "final_kept_min", "hidden", "connections", "examples"):
            res["arms"][arm][m] = [r[m] for r in rr]
        km = np.mean([r["kept_matrix"] for r in rr], axis=0)
        res["arms"][arm]["kept_matrix_mean"] = km.tolist()
        print(f"{arm}: mastered all 5 on {sum(res['arms'][arm]['mastered_all'])}/{len(seeds)}; final kept mean {np.mean(res['arms'][arm]['final_kept_mean']):.3f} (worst seed {np.min(res['arms'][arm]['final_kept_min']):.2f}); "
              f"hidden {np.bincount(res['arms'][arm]['hidden']).tolist()}; connections median {np.median(res['arms'][arm]['connections'])}; examples median {np.median(res['arms'][arm]['examples'])}")
        print("  kept matrix (row = after learning skill i, column = skill j):")
        for row in km:
            print("   ", " ".join(f"{v:.2f}" for v in row))
    j = protocol.judge(pred, res); print("verdict:", j["verdict"])
    if not a.dry:
        # the judge reads only per-seed lists; the matrix is kept alongside
        res_for_report = {"arms": {k: {m: v for m, v in d.items() if m != "kept_matrix_mean"} for k, d in res["arms"].items()}}
        protocol.report(EXP, res_for_report, notes="Mean kept matrices in gr008_results.json")
        json.dump(res, open("gr008_results.json", "w"))


if __name__ == "__main__":
    main()
