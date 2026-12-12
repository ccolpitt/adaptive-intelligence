"""gr003: learn task A, then task B on the same network. Four ways, one scratch control.

Representation choice: 3 inputs, 2 outputs, task A is read from output 0, task B from output 1.
Phase 1 trains A with the gate rule (gr002). Every arm then starts from the same A-trained network.
"""
import argparse, json
import numpy as np
from ma import *

EXP = "gr003-second-skill"
SEEDS = list(range(300, 320))
PAIRS = {
    "P1_same_ab_to_same_bc": ("same_ab", "same_bc"),
    "P2_same_ab_to_parity3": ("same_ab", "parity3"),
    "P3_and_or_to_same_ab": ("and_then_or3", "same_ab"),
    "P4_same_ab_to_and_or": ("same_ab", "and_then_or3"),
    "P5_and3_to_or3": ("and3", "or3"),
    "P6_parity3_to_same_ab": ("parity3", "same_ab"),
}
DESC = {
    "scratch": "B learned on a fresh network (no A first); reference for the cost of B",
    "plain": "train on B only, gate rule may add a node (connected to B's output)",
    "revisit": "train on A and B questions together (A's questions mixed back in at every step)",
    "protect_freeze": "before B: silence each hidden node, find those A depends on (score drop > 0), set plasticity of their incoming connections and bias to 0; then train on B only",
    "protect_soft": "as protect_freeze but plasticity 0.1",
    "grow_frozen": "freeze every connection into a hidden node, add one new node for B immediately (fed by inputs and old hidden nodes, feeding B's output), train B only",
}


def phase_a(A, seed):
    for tryk in range(6):
        rng = np.random.default_rng(seed * 100 + tryk)
        net = fresh(3, 2, rng)
        st = train_mt(net, {0: ALL3[A]}, rng, aligned=True, connect_all=True)
        if st is not None:
            return net, rng
    raise RuntimeError("A never mastered")


def run(arm, A, B, seed):
    ta, tb = ALL3[A], ALL3[B]
    net, rng = phase_a(A, seed)
    a_hidden = net.n_hidden
    if arm == "scratch":
        rng = np.random.default_rng(seed * 100 + 77)
        net = fresh(3, 2, rng)
    active = {1: tb}
    if arm == "revisit":
        active = {0: ta, 1: tb}
    if arm.startswith("protect"):
        val = 0.0 if arm == "protect_freeze" else 0.1
        for n, imp in importance(net, ta, 0).items():
            if imp > 0:
                set_plasticity_into(net, n, val)
    if arm == "grow_frozen":
        for n in net.hidden_ids:
            set_plasticity_into(net, n, 0.0)
        add_aligned_node(net, REP.inputs(tb), masked_y(net, REP.inputs(tb), active), rng, connect_all=True)
    steps = train_mt(net, active, rng, aligned=True, connect_all=True)
    return dict(steps=steps, b_mastered=int(steps is not None),
                a_kept=score_col(net, ta, 0), b_score=score_col(net, tb, 1),
                hidden=net.n_hidden, a_hidden=a_hidden,
                examples=None if steps is None else steps * len(tb.cases) * len(active))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    seeds = SEEDS[:a.seeds]
    pred = {"all": [
        {"measure": "a_kept:P2_same_ab_to_parity3", "arm": "plain", "is": "<", "value": 0.95, "stat": "mean"},
        {"measure": "a_kept:P2_same_ab_to_parity3", "arm": "revisit", "is": ">=", "value": 0.99, "stat": "mean"},
        {"measure": "a_kept:P2_same_ab_to_parity3", "arm": "protect_freeze", "is": ">=", "value": 0.99, "stat": "mean"},
        {"measure": "a_kept:P2_same_ab_to_parity3", "arm": "protect_soft", "is": "<", "value": 0.99, "stat": "mean"},
        {"measure": "a_kept:P2_same_ab_to_parity3", "arm": "grow_frozen", "is": ">=", "value": 0.99, "stat": "mean"},
        {"measure": "b_mastered:P2_same_ab_to_parity3", "arm": "grow_frozen", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "examples:P2_same_ab_to_parity3", "arm": "grow_frozen", "is": "<", "than_arm": "revisit", "times": 0.5},
        {"measure": "steps:P2_same_ab_to_parity3", "arm": "grow_frozen", "is": "<", "than_arm": "scratch", "times": 1.0},
    ]}
    if not a.dry:
        protocol.register(dict(
            id=EXP, agent="growth",
            question="After learning A, how do plain training, revisiting A, protecting the nodes A depends on, and growing a frozen-around node compare on keeping A, learning B, and cost of B vs learning B from scratch?",
            hypothesis="Plain training of B rewrites hidden nodes A relies on (new nodes are wired to every output, so B's error reaches A's node), so A is damaged (10-seed pilot: mean 0.85-0.94 kept). Revisiting, protecting and growing each keep A. "
                       "When B needs one more feature than A's nodes give (parity3 after same_ab), reusing A's frozen node and adding one new node is faster than scratch.",
            prediction=pred, arms=DESC, tasks=sorted({t for p in PAIRS.values() for t in p}), representation=REP.key, seeds=seeds,
            budget={"steps": 5000, "max_hidden": 6, "rate": 0.5, "new_node_init": "aligned (gr005)"},
            command="cd growing_networks/work/growth && python gr003_second_skill.py",
            script="growing_networks/work/growth/gr003_second_skill.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gr002-reach-smallest"],
            source="Revisit/rehearsal and parameter-protection (EWC, Kirkpatrick 2017) and frozen-column growth (progressive networks, Rusu 2016) from memory."))
    res = {"arms": {arm: {} for arm in DESC}}
    for arm in DESC:
        for pn, (A, B) in PAIRS.items():
            rr = [run(arm, A, B, s) for s in seeds]
            for m in ("steps", "b_mastered", "a_kept", "b_score", "hidden", "examples"):
                res["arms"][arm][f"{m}:{pn}"] = [r[m] for r in rr]
    for pn in PAIRS:
        print(pn)
        for arm in DESC:
            r = res["arms"][arm]
            st = sorted(np.inf if s is None else s for s in r[f"steps:{pn}"])
            ex = sorted(np.inf if s is None else s for s in r[f"examples:{pn}"])
            print(f"  {arm:<15} B mastered {sum(r['b_mastered:'+pn])}/{len(seeds)}  A kept mean {np.mean(r['a_kept:'+pn]):.2f} min {np.min(r['a_kept:'+pn]):.2f}  "
                  f"median steps {st[len(st)//2]}  median examples {ex[len(ex)//2]}  hidden {np.bincount(r['hidden:'+pn]).tolist()}")
    j = protocol.judge(pred, res); print("verdict:", j["verdict"])
    if not a.dry:
        protocol.report(EXP, res)
        json.dump(res, open("gr003_results.json", "w"))


if __name__ == "__main__":
    main()
