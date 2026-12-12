"""v001: does the cheap record (node vector, version 1) tell the same as the expensive test (switching a node off)?

For each network we compare, over (task, hidden node) pairs where the node already existed when the task was taught:
  record  = V[h, t], the running average of attribution gathered while task t was trained (free),
  fresh   = attribution recomputed on the finished network (one backward pass per task),
  D       = ablation effect: accuracy of task t minus accuracy with node h's activation set to zero (one forward pass per pair).
Networks: 8 and 16 tasks (random truth tables of 5 inputs, 32 questions each), protection by freezing (every task kept),
two wirings of new nodes (reads inputs and all hidden nodes / reads inputs only).
"""
import argparse, json, sys, time
import numpy as np
from vrun import *

EXP = "v001-record-against-ablation"


def midrank(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    i = 0
    s = a[order]
    while i < len(a):
        j = i
        while j + 1 < len(a) and s[j + 1] == s[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def auc(score, pos):
    pos = np.asarray(pos, bool)
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return None
    r = midrank(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(midrank(a), midrank(b))[0, 1])


def compare(net, x, Y, K, H_after):
    """Collect record, fresh attribution and D for every (task, node) pair that existed when the task was taught."""
    rec, fre, D, task_of = [], [], [], []
    top1 = []
    sp_rec, sp_fre = [], []
    for t in range(K):
        Ht = H_after[t]
        if Ht == 0:
            continue
        _, _, attr, _, _ = net.fwd_bwd(x, Y[:, t], t, want_attr=True)
        base = net.accuracy(x, Y, t)
        d = np.array([base - net.accuracy(x, Y, t, ablate=h) for h in range(Ht)])
        r = net.V[:Ht, t].copy(); f = attr[:Ht].copy()
        rec += list(r); fre += list(f); D += list(d); task_of += [t] * Ht
        if (d > 0).any():
            top1.append(float(d[int(np.argmax(r))] > 0))
        s1, s2 = spearman(r, d), spearman(f, d)
        if s1 is not None: sp_rec.append(s1)
        if s2 is not None: sp_fre.append(s2)
    rec, fre, D, task_of = map(np.array, (rec, fre, D, task_of))
    pos = D > 0
    pos2 = D >= 0.125                       # a strict test: ablating the node makes at least 4 of 32 questions wrong
    # normalise the record per task for a common threshold
    rn = rec.copy()
    for t in set(task_of):
        mk = task_of == t
        rn[mk] = rec[mk] / (rec[mk].max() + 1e-12)
    pred = rn > 0.10
    tp = int((pred & pos).sum()); fp = int((pred & ~pos).sum()); fn = int((~pred & pos).sum()); tn = int((~pred & ~pos).sum())
    return dict(pairs=int(len(D)), share_matter=float(pos.mean()), share_strict=float(pos2.mean()), auc_record_strict=auc(rec, pos2), auc_fresh_strict=auc(fre, pos2), spearman_D_record_pairs=spearman(rec, D), auc_record=auc(rec, pos), auc_fresh=auc(fre, pos),
                spearman_record=float(np.mean(sp_rec)) if sp_rec else None, spearman_fresh=float(np.mean(sp_fre)) if sp_fre else None,
                top1_record=float(np.mean(top1)) if top1 else None,
                agree_threshold=float((tp + tn) / max(len(D), 1)), precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1))


def one(seed, wiring, K, n_in=5):
    Y = random_tables(n_in, 32, np.random.default_rng(10_000 + seed))[:, :K]
    r, net = run_sequence(seed, Y, n_in, wiring=wiring, protection="freeze", marks=(K,))
    H_after = [row["hidden"] for row in r["rows"]]
    x = truth_table_inputs(n_in)
    out = compare(net, x, Y, K, H_after)
    out["hidden"] = net.H
    out["kept"] = r["snaps"][K]["kept"]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pilot", action="store_true"); a = ap.parse_args()
    SEEDS = list(range(0, 5)) if a.pilot else list(range(5000, 5010))
    arms = {}
    for wiring in ("all", "inputs"):
        for K in (8, 16):
            arms[f"{wiring}_{K}"] = (wiring, K)
    if not a.pilot:
        from swarm_import import protocol
        pred = {"all": []}
        for k in arms:
            pred["all"].append({"measure": "auc_record_strict", "arm": k, "is": ">=", "value": 0.85, "stat": "median"})
            pred["all"].append({"measure": "spearman_record", "arm": k, "is": ">=", "value": 0.6, "stat": "median"})
        _reg = protocol.register if EXP not in protocol.experiments() else (lambda r: None)
        _reg(dict(
            id=EXP, agent="vectors",
            question="Does the free record of attribution (version 1 of the node vector) pick out the same nodes as the expensive test of switching each node off?",
            hypothesis="The record agrees with the ablation effect: over (task, node) pairs where the node existed when the task was taught, the record separates nodes that matter (ablating them lowers the task's accuracy) from those that do not where 'matters' means ablating the node makes at least 4 of the task's 32 questions wrong, with an area under the ROC curve (the chance that a random node that matters has a larger record than a random node that does not) of at least 0.85, and the record's ranking of nodes within a task correlates with the ablation effect's ranking at Spearman 0.6 or more (medians over 10 runs). Refuted if either median is lower in any of the four settings.",
            prediction=pred, arms={k: f"freeze protection, new nodes read {w}, {K} tasks" for k, (w, K) in arms.items()},
            tasks=["random_truth_tables_5_inputs_x32"], representation="signed, complete question lists, one output node per task",
            seeds=SEEDS, budget={"max_steps_per_task": 3000, "max_hidden": 64, "stall_window": 100},
            command="cd growing_networks/work/vectors && taskset -c 4 ../../../.venv/bin/python v001_record.py",
            script="growing_networks/work/vectors/v001_record.py",
            components=protocol.component_versions(["experiment protocol", "verdict calculator"]),
            follows=["gr023-nodes-against-skills"]))
    res = {"arms": {}}
    for k, (w, K) in arms.items():
        A = res["arms"].setdefault(k, {})
        t0 = time.time()
        for s in SEEDS:
            o = one(s, w, K)
            for m, v in o.items():
                A.setdefault(m, []).append(v)
        med = lambda m: float(np.median([v for v in A[m] if v is not None]))
        print(f"{k:10s} hidden {med('hidden'):.0f} kept {np.mean(A['kept']):.1f}/{K} matter-share {med('share_matter'):.2f}/{med('share_strict'):.2f} AUC record {med('auc_record'):.3f} fresh {med('auc_fresh'):.3f} STRICT rec {med('auc_record_strict'):.3f} fresh {med('auc_fresh_strict'):.3f} "
              f"spearman rec {med('spearman_record'):.2f} fresh {med('spearman_fresh'):.2f} top1 {med('top1_record'):.2f} thr-agree {med('agree_threshold'):.2f} prec {med('precision'):.2f} rec {med('recall'):.2f}  {time.time()-t0:.0f}s", flush=True)
    if not a.pilot:
        from swarm_import import protocol
        j = protocol.judge(pred, res)
        print("verdict:", j["verdict"], [(q["measure"], q["arm"], p["verdict"], p.get("left")) for q, p in zip(pred["all"], j["parts"])])
        protocol.report(EXP, res)
        json.dump(res, open("v001_results.json", "w"))


if __name__ == "__main__":
    main()
