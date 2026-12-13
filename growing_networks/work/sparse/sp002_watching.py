"""sp002: does watching which neurons fire now say which neurons matter?

For the sparsest arm that keeps every task (default e_relu_gate_pen; --arm to change), on the three-skill set, seeds 6100 to 6109
(not used in sp001). For every (task, hidden neuron) pair the ground truth is switching the neuron off for that task and counting the
questions (of 64) that go wrong. Five ways to rank neurons for a task (as the coordinator's probe_vs_vector.py): record (stored vector:
running average of |activation x gradient| gathered during training), fresh (the same recomputed on the finished network),
fires (mean output size), fires_x_out (mean output size x the size of the neuron's weight to the answer), agrees (|correlation| of
the neuron's output with the task's answers). AUC = chance that a neuron that matters is ranked above one that does not (0.5 = coin
toss). `matters` = at least 8 of 64 questions go wrong when it is off ("strict") or at least 1 ("any").
Pairs are pooled per seed. "all pairs" includes neurons that never fire for the task (switching them off changes nothing by
construction: the easy part); "firing pairs" keeps only neurons that fire on at least one question of the task (the real test).

    taskset -c 1 .venv/bin/python growing_networks/work/sparse/sp002_watching.py [--dry] [--arm NAME]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from splib import *  # noqa: E402,F401,F403
HERE = Path(__file__).resolve().parent

EXP = "sp002-does-watching-work-now"
SEEDS = list(range(6100, 6110))
METHODS = ("record", "fresh", "fires", "fires_x_out", "agrees")
KW = {"a_tanh": {}, "b_relu": {}, "c_relu_pen": {"lam": 0.01}, "d_gate": {}, "e_relu_gate_pen": {"lam": 0.01, "lam_g": 0.003}}
SIZES = (8, 12, 16, 24, 32, 48)


def auc(score, pos):
    pos = np.asarray(pos, bool)
    score = np.asarray(score, float)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s = score[order]
    i = 0
    r = np.empty(len(score))
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        r[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    ranks[order] = r
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def one(seed, arm):
    Y, skill = make_tasks("struct", seed)
    net0, r0 = shared_search(Y, skill, 6, arm, seed, sizes=SIZES, **KW[arm])
    H = r0["H"]
    if r0["kept"] != Y.shape[1]:
        return dict(all_kept=0, hidden=H)
    kw = KW[arm]
    net = Shared(6, Y.shape[1], H, arm, seed * 7 + H, lam=kw.get("lam"), lam_g=kw.get("lam_g", 0.0))
    r = net.train(Y, max_steps=6000, record=True)
    V = r["V"]
    K = Y.shape[1]
    f = net.forward()
    fire = net.fires(f)
    o = f["o"]
    gr, _, attr = net.grad(Y, np.arange(K), f, want_attr=True)
    fires = np.abs(o).mean(1)
    fxo = fires * np.abs(net.p["v"])[None, :]
    yc = Y.T - Y.T.mean(1, keepdims=True)
    oc = o - o.mean(1, keepdims=True)
    agrees = np.abs(np.einsum("tqh,tq->th", oc, yc)) / (np.sqrt((oc ** 2).sum(1) * (yc ** 2).sum(1, keepdims=True)) + 1e-12)
    sc = dict(record=V, fresh=attr, fires=fires, fires_x_out=fxo, agrees=agrees)
    wrong = np.zeros((K, H))
    for h in range(H):
        fa = net.forward(ablate=h)
        wrong[:, h] = ((fa["z"] > 0) != (Y.T > 0)).sum(1)
    fires_any = fire.any(1)
    out = dict(all_kept=1, hidden=H, share_pairs_matter=float((wrong >= 8).mean()), share_pairs_matter_any=float((wrong >= 1).mean()),
               share_pairs_firing=float(fires_any.mean()),
               share_firing_pairs_matter=float((wrong[fires_any] >= 8).mean()) if fires_any.any() else None)
    for thr, tag in ((8, "strict"), (1, "any")):
        pos = wrong >= thr
        for m in METHODS:
            out[f"auc_{tag}_all_{m}"] = auc(sc[m].ravel(), pos.ravel())
            out[f"auc_{tag}_firing_{m}"] = auc(sc[m][fires_any], pos[fires_any]) if fires_any.any() else None
    top = []
    for m in METHODS:
        hit = []
        for t in range(K):
            if (wrong[t] >= 1).any():
                hit.append(float(wrong[t, int(np.argmax(sc[m][t]))] >= 1))
        out[f"top1_{m}"] = float(np.mean(hit)) if hit else None
    return out


def prediction():
    return {"all": [
        {"measure": "auc_strict_all_fires", "arm": "watch", "is": ">=", "value": 0.9},
        {"measure": "auc_strict_firing_fires", "arm": "watch", "is": ">=", "value": 0.85},
        {"measure": "gap_record_minus_fires_all", "arm": "watch", "is": "<", "value": 0.0},
        {"measure": "gap_fresh_minus_fires_firing", "arm": "watch", "is": "<", "value": 0.0},
    ]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--arm", default="e_relu_gate_pen")
    ap.add_argument("--seeds", default=None)
    a = ap.parse_args()
    seeds = SEEDS if a.seeds is None else [int(s) for s in a.seeds.split(",")]
    from swarm import protocol
    reg = (not a.dry) and a.seeds is None
    if reg and EXP not in protocol.experiments():
        protocol.register(dict(
            id=EXP, agent="sparse",
            question=f"On the sparsest arm that keeps every task ({a.arm}), does ranking neurons by whether they fire say which ones matter "
                     "for a task, and does a stored vector or a gradient probe add anything?",
            hypothesis="With ReLU and a gate, neurons are exactly silent, and a silent neuron cannot matter, so watching firing separates "
                       "neurons that matter from neurons that do not far better than the coin toss of tanh networks (0.51 to 0.60). A one-seed "
                       "pilot (seed 6199, not in this run) gave AUC 0.98 over all pairs and 0.95 over firing pairs for mean output size. "
                       "Predicted: fires scores at least 0.9 over all pairs and 0.85 over firing pairs, and beats both the stored vector and "
                       "the recomputed gradient probe (which the pilot put at 0.87 and 0.69 to 0.72).",
            prediction=prediction(), arms={"watch": f"{a.arm} at the smallest size that keeps all 32 tasks"},
            tasks=["struct (three skills, 6 inputs, 32 tasks)"], representation="signed inputs, cross-entropy, Adam",
            seeds=seeds, budget={"max_steps": 6000},
            command=f"taskset -c 1 .venv/bin/python growing_networks/work/sparse/sp002_watching.py --arm {a.arm}",
            script="growing_networks/work/sparse/sp002_watching.py",
            components=protocol.component_versions(["experiment protocol", "verdict calculator"])))
    rows = []
    for s in seeds:
        t = time.time()
        r = one(s, a.arm)
        r["seed"] = s
        rows.append(r)
        print("seed", s, "H", r["hidden"], "kept", r["all_kept"], "%.0fs" % (time.time() - t), flush=True)
    good = [r for r in rows if r["all_kept"]]
    res = {"arms": {"watch": {}}}
    A = res["arms"]["watch"]
    for r in good:
        for k, v in r.items():
            A.setdefault(k, []).append(v)
        for tag in ("all", "firing"):
            A.setdefault(f"gap_record_minus_fires_{tag}", []).append(
                None if r[f"auc_strict_{tag}_record"] is None or r[f"auc_strict_{tag}_fires"] is None else r[f"auc_strict_{tag}_record"] - r[f"auc_strict_{tag}_fires"])
            A.setdefault(f"gap_fresh_minus_fires_{tag}", []).append(
                None if r[f"auc_strict_{tag}_fresh"] is None or r[f"auc_strict_{tag}_fires"] is None else r[f"auc_strict_{tag}_fresh"] - r[f"auc_strict_{tag}_fires"])
    (HERE / f"sp002_{a.arm}_rows.json").write_text(json.dumps(rows, default=float))
    med = lambda v: float(np.median([x for x in v if x is not None])) if any(x is not None for x in v) else float("nan")  # noqa: E731
    print(f"\nkept all tasks on {len(good)} of {len(rows)} seeds; hidden median {med(A['hidden']):.0f}; "
          f"share of pairs where the neuron matters (8+ wrong) {med(A['share_pairs_matter']):.2f}, fires for the task {med(A['share_pairs_firing']):.2f}, "
          f"matters among firing pairs {med(A['share_firing_pairs_matter']):.2f}")
    print(f"{'method':12s} {'AUC strict all':>15s} {'strict firing':>14s} {'any all':>9s} {'any firing':>11s} {'top pick matters':>17s}")
    for m in METHODS:
        print(f"{m:12s} {med(A['auc_strict_all_' + m]):15.3f} {med(A['auc_strict_firing_' + m]):14.3f} {med(A['auc_any_all_' + m]):9.3f} "
              f"{med(A['auc_any_firing_' + m]):11.3f} {med(A['top1_' + m]):17.2f}")
    if not reg:
        print(json.dumps(protocol.judge(prediction(), res)))
    else:
        e = protocol.report(EXP, res, agent="sparse")
        print("verdict", e["verdict"], json.dumps(e["judge"]))


if __name__ == "__main__":
    main()
