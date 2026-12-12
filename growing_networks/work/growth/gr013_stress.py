"""gr013: does protection matter once the slip is fixed? Six of the seven three-input skills in a random order
on one network, and does one-pass pull pick the same nodes as silencing?"""
import argparse, json, os, time
import numpy as np
from share import *

EXP = "gr013-stress-and-pull"
SEEDS = list(range(1100, 1120))
POOL = ["same_ab", "same_bc", "same_ac", "and3", "or3", "and_then_or3", "parity3"]
ARMS = {
    "plain": "each skill trained alone, new node when stalled, nothing protected",
    "freeze_read": "freeze incoming connections of every node whose silencing lowers an old skill",
    "graded": "plasticity into a node = 1 - largest silencing drop",
    "pull_freeze": "freeze nodes with one-pass sensitivity above 5% of the largest",
    "keep_apart": "old nodes frozen, new node from inputs only, new output cannot read old nodes",
}
MEAS = ["mastered_each", "kept_mean", "kept_min", "all_kept", "hidden", "conn_nonzero", "examples"]


def seq_for(seed):
    r = np.random.default_rng(seed + 7)
    names = list(r.permutation(POOL)[:6])
    return [ALL3[n] for n in names]


def agreement(seed):
    """Plain training; at every skill start compare the nodes chosen by silencing and by pull."""
    seq = seq_for(seed)
    rng = np.random.default_rng(seed)
    net = fresh(3, len(seq), rng)
    rows = []
    for i, t in enumerate(seq):
        if i > 0 and net.n_hidden > 0:
            old = {j: seq[j] for j in range(i)}
            dep = dependence_silence(net, old)
            sens = sensitivity(net, old)
            a = {n for n, v in dep.items() if v > 0}
            mx = max(sens.values())
            b = {n for n, v in sens.items() if v > 0.05 * mx}
            tp = len(a & b); rows.append((tp, len(a), len(b), int(a == b), net.n_hidden))
        train(net, {i: t}, rng)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args(); seeds = SEEDS[:a.seeds]
    pred = {"all": [
        {"measure": "kept_mean", "arm": "plain", "is": "<", "value": 0.995, "stat": "mean"},
        {"measure": "kept_mean", "arm": "freeze_read", "is": ">", "than_arm": "plain", "stat": "mean"},
        {"measure": "kept_mean", "arm": "pull_freeze", "is": ">", "than_arm": "plain", "stat": "mean"},
        {"measure": "kept_mean", "arm": "keep_apart", "is": ">=", "value": 0.999, "stat": "mean"},
        {"measure": "hidden", "arm": "keep_apart", "is": ">", "than_arm": "plain", "stat": "mean"},
        {"measure": "set_match", "arm": "pull_vs_silence", "is": ">=", "value": 0.9, "stat": "mean"},
    ]}
    if not a.dry:
        protocol.register(dict(
            id=EXP, agent="growth",
            question="With the slip fixed, does protecting old skills still matter over six skills in random order (from same_ab, same_bc, same_ac, and3, or3, and_then_or3, parity3), and does the one-pass pull pick the same nodes to freeze as silencing?",
            hypothesis="Plain training now loses a little over longer sequences, protection removes it, keeping apart uses the most nodes; the one-pass pull picks the same set of nodes as silencing in at least 90% of steps.",
            prediction=pred, arms={**ARMS, "pull_vs_silence": "plain-training trajectory; at each skill start, set of nodes with silencing drop>0 vs set with pull>5% of max; set_match=1 if equal"},
            tasks=POOL, representation=REP.key, seeds=seeds,
            budget={"steps_per_skill": 5000, "max_hidden": 6, "rate": 0.5},
            command="cd growing_networks/work/growth && python gr013_stress.py",
            script="growing_networks/work/growth/gr013_stress.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gr012-sharing-four-skills"]))
    res = {"arms": {k: {} for k in ARMS}}
    for arm in ARMS:
        rr = [run_sequence(arm, s, seq=seq_for(s))[0] for s in seeds]
        res["arms"][arm] = {m: [r[m] for r in rr] for m in MEAS}
        r = res["arms"][arm]
        print(f"{arm:12s} mastered {np.mean(r['mastered_each']):.2f} kept {np.mean(r['kept_mean']):.3f} worst {np.min(r['kept_min']):.2f} all-kept {np.mean(r['all_kept']):.2f} "
              f"hidden {np.mean(r['hidden']):.2f} nz {np.mean(r['conn_nonzero']):.1f} ex {np.median(r['examples']):.0f}", flush=True)
    rows = [row for s in seeds for row in agreement(s)]
    per_seed = []
    for s in seeds:
        rs = agreement(s); per_seed.append(float(np.mean([x[3] for x in rs])) if rs else 1.0)
    tp = sum(r[0] for r in rows); na = sum(r[1] for r in rows); nb = sum(r[2] for r in rows)
    res["arms"]["pull_vs_silence"] = {"set_match": per_seed}
    print(f"pull vs silencing: {len(rows)} skill starts; same set {np.mean([r[3] for r in rows]):.3f}; recall {tp/max(na,1):.3f} precision {tp/max(nb,1):.3f}")
    j = protocol.judge(pred, res); print("verdict:", j["verdict"])
    if not a.dry:
        protocol.report(EXP, res); json.dump(dict(res=res, agreement_rows=rows), open("gr013_results.json", "w"))


if __name__ == "__main__":
    main()
