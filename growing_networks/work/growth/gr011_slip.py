"""gr011: how much of the 'damage from plain training' (gr003, gr008) was the ordering slip?
slip = ma.train_mt (target built before the gradient step, alignment reads the net after it)
fixed = ma2.train_mt (target rebuilt before the alignment). Same fresh seeds, plain arm only."""
import argparse, json
import numpy as np
import ma, ma2
from lib import *

EXP = "gr011-slip-fix"
SEEDS = list(range(900, 920))
PAIRS = {"P1_same_ab_to_same_bc": ("same_ab", "same_bc"), "P2_same_ab_to_parity3": ("same_ab", "parity3"),
         "P3_and_or_to_same_ab": ("and_then_or3", "same_ab"), "P4_same_ab_to_and_or": ("same_ab", "and_then_or3"),
         "P5_and3_to_or3": ("and3", "or3"), "P6_parity3_to_same_ab": ("parity3", "same_ab")}
SEQ = ["same_ab", "same_bc", "same_ac", "parity3", "and_then_or3"]
ARMS = {"plain_slip": "plain training of the newest skill with round-one code (ma.py)",
        "plain_fixed": "plain training of the newest skill with the target rebuilt before the node is aligned (ma2.py)"}


def pair(M, A, B, seed):
    ta, tb = M.ALL3[A], M.ALL3[B]
    for tryk in range(6):
        rng = np.random.default_rng(seed * 100 + tryk)
        net = M.fresh(3, 2, rng)
        if M.train_mt(net, {0: ta}, rng, aligned=True, connect_all=True) is not None:
            break
    st = M.train_mt(net, {1: tb}, rng, aligned=True, connect_all=True)
    return M.score_col(net, ta, 0), int(st is not None)


def seq(M, seed):
    rng = np.random.default_rng(seed)
    net = M.fresh(3, len(SEQ), rng)
    ok = 1
    for i, n in enumerate(SEQ):
        st = M.train_mt(net, {i: M.ALL3[n]}, rng, aligned=True, connect_all=True)
        ok &= int(st is not None)
    kept = [M.score_col(net, M.ALL3[n], j) for j, n in enumerate(SEQ)]
    return float(np.mean(kept)), float(np.min(kept)), ok, net.n_hidden


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    pred = {"all": [
        {"measure": "seq_kept_mean", "arm": "plain_slip", "is": "<", "value": 0.95, "stat": "mean"},
        {"measure": "seq_kept_mean", "arm": "plain_fixed", "is": ">", "than_arm": "plain_slip", "stat": "mean"},
        {"measure": "seq_kept_mean", "arm": "plain_fixed", "is": "<", "value": 0.99, "stat": "mean"},
        {"measure": "a_kept:P2_same_ab_to_parity3", "arm": "plain_fixed", "is": ">", "than_arm": "plain_slip", "stat": "mean"},
    ]}
    if not a.dry:
        protocol.register(dict(
            id=EXP, agent="growth",
            question="How much of the damage that plain training did to old skills in gr003 and gr008 came from the ordering slip (target built before the step, new node aligned after it)?",
            hypothesis="The slip gave new nodes stray connections to other skills' outputs, so part of the damage was the slip: with it fixed, plain training keeps more (a higher mean kept than with the slip) but still not everything (below 0.99), because the new skill's error still reaches old skills' nodes.",
            prediction=pred, arms=ARMS, tasks=sorted(set(SEQ) | {t for p in PAIRS.values() for t in p}), representation=REP.key, seeds=SEEDS,
            budget={"steps": 5000, "max_hidden": 6, "rate": 0.5},
            command="cd growing_networks/work/growth && python gr011_slip.py",
            script="growing_networks/work/growth/gr011_slip.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gr003-second-skill", "gr008-skill-sequence"]))
    res = {"arms": {k: {} for k in ARMS}}
    for arm, M in (("plain_slip", ma), ("plain_fixed", ma2)):
        r = res["arms"][arm]
        for pn, (A, B) in PAIRS.items():
            rr = [pair(M, A, B, s) for s in SEEDS]
            r[f"a_kept:{pn}"] = [x[0] for x in rr]; r[f"b_mastered:{pn}"] = [x[1] for x in rr]
        rr = [seq(M, s) for s in SEEDS]
        r["seq_kept_mean"] = [x[0] for x in rr]; r["seq_kept_min"] = [x[1] for x in rr]
        r["seq_mastered_all"] = [x[2] for x in rr]; r["seq_hidden"] = [x[3] for x in rr]
        print(arm, {k: round(float(np.mean(v)), 3) for k, v in r.items()})
    print("verdict:", protocol.judge(pred, res)["verdict"])
    if not a.dry:
        protocol.report(EXP, res); json.dump(res, open("gr011_results.json", "w"))


if __name__ == "__main__":
    main()
