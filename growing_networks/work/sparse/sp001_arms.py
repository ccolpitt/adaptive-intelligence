"""sp001: ways to be silent. One shared network, one shared answer neuron, the task given as an instruction (one-hot task number
reaching the hidden neurons as a bias row G, or as a gate row g). Five arms, three skill set (struct) and random tables, ten seeds.

    taskset -c 1 .venv/bin/python growing_networks/work/sparse/sp001_arms.py [--dry] [--seeds 6000,6001]

Rows are appended to sp001_rows.jsonl (resumable). Reads the rows and reports at the end.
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

EXP = "sp001-ways-to-be-silent"
SEEDS = list(range(6000, 6010))
KINDS = ["struct", "random"]
SIZES = {"struct": (8, 12, 16, 24, 32, 48), "random": (32, 48, 64)}
ARM_KW = {"a_tanh": {}, "b_relu": {}, "c_relu_pen": {"lam": 0.01}, "d_gate": {},
          "e_relu_gate_pen": {"lam": 0.01, "lam_g": 0.003}}
ROWS = HERE / "sp001_rows.jsonl"


def one(kind, seed):
    Y, skill = make_tasks(kind, seed)
    K = Y.shape[1]
    rows = []
    sep = {act: separate(Y, 6, seed, act, restarts=2, max_steps=2000) for act in ("tanh", "relu")}
    rows.append(dict(kind=kind, seed=seed, arm="separate",
                     sep={a: {k: (v if k != "hidden" else float(np.mean(v))) for k, v in r.items()} for a, r in sep.items()}))
    for arm, kw in ARM_KW.items():
        t = time.time()
        net, r = shared_search(Y, skill, 6, arm, seed, sizes=SIZES[kind], **kw)
        fr = net.firing_report(skill)
        rows.append(dict(kind=kind, seed=seed, arm=arm, H=r["H"], kept=r["kept"], K=K, steps=r["steps"],
                         train_charged=r["charged"], train_honest=r["honest"],
                         search_charged=r["search_charged"], search_honest=r["search_honest"],
                         memory=net.memory(), memory_live=net.memory(live_only=True), fr=fr, secs=time.time() - t))
    return rows


def summarise(rows):
    res = {"arms": {}}
    by = {}
    for r in rows:
        by.setdefault((r["kind"], r["seed"]), {})[r["arm"]] = r
    for (kind, seed), d in sorted(by.items()):
        sep = d.get("separate")
        if sep is None:
            continue
        S = sep["sep"]
        best_train = min(S["tanh"]["charged_final"], S["relu"]["charged_final"])
        best_search = min(S["tanh"]["charged"], S["relu"]["charged"])
        best_qc = min(S["tanh"]["q_charged"], S["relu"]["q_charged"])
        best_qh = min(S["tanh"]["q_honest"], S["relu"]["q_honest"])
        best_par = min(S["tanh"]["params"], S["relu"]["params"])
        A = res["arms"].setdefault("separate", {})
        for k, v in (("kept", max(S["tanh"]["kept"], S["relu"]["kept"])), ("train_final", best_train), ("train_search", best_search),
                     ("q_charged", best_qc), ("q_honest", best_qh), ("params", best_par),
                     ("hidden_tanh", S["tanh"]["hidden"]), ("hidden_relu", S["relu"]["hidden"])):
            A.setdefault(f"{k}:{kind}", []).append(v)
        for arm, r in d.items():
            if arm == "separate":
                continue
            A = res["arms"].setdefault(arm, {})
            fr = r["fr"]
            vals = dict(kept=r["kept"], all_kept=int(r["kept"] == r["K"]), hidden=r["H"],
                        share_per_question=fr["share_per_question"], share_union=fr["share_union"], share_core=fr["share_core"],
                        share_live=fr["share_live_network"],
                        overlap_core_same=fr["overlap_core_same"], overlap_core_diff=fr["overlap_core_diff"],
                        overlap_union_same=fr["overlap_union_same"], overlap_union_diff=fr["overlap_union_diff"],
                        q_charged=fr["charged_per_question"], q_honest=fr["honest_per_question"],
                        train_final=r["train_charged"], train_search=r["search_charged"],
                        memory=r["memory"], memory_live=r["memory_live"],
                        ratio_q_charged=fr["charged_per_question"] / best_qc, ratio_q_honest=fr["honest_per_question"] / best_qh,
                        ratio_train_final=r["train_charged"] / best_train, ratio_train_search=r["search_charged"] / best_search,
                        ratio_memory=r["memory"] / best_par, ratio_memory_live=r["memory_live"] / best_par)
            if fr["overlap_core_same"] is not None and fr["overlap_core_diff"] is not None:
                vals["overlap_gap_core"] = fr["overlap_core_same"] - fr["overlap_core_diff"]
                vals["overlap_gap_union"] = fr["overlap_union_same"] - fr["overlap_union_diff"]
            for k, v in vals.items():
                A.setdefault(f"{k}:{kind}", []).append(v)
    return res


def prediction():
    P = []
    for arm in ("a_tanh", "d_gate"):
        P.append({"measure": "share_per_question:struct", "arm": arm, "is": ">=", "value": 0.9})
    P.append({"measure": "share_per_question:struct", "arm": "b_relu", "is": "<", "value": 0.6})
    P.append({"measure": "share_per_question:struct", "arm": "e_relu_gate_pen", "is": "<", "value": 0.2})
    P.append({"measure": "all_kept:struct", "arm": "e_relu_gate_pen", "is": ">=", "value": 1})
    P.append({"measure": "overlap_gap_core:struct", "arm": "e_relu_gate_pen", "is": ">", "value": 0.0})
    P.append({"measure": "ratio_q_charged:struct", "arm": "e_relu_gate_pen", "is": ">", "value": 1.0})
    P.append({"measure": "ratio_q_honest:struct", "arm": "e_relu_gate_pen", "is": ">", "value": 1.0})
    P.append({"measure": "ratio_train_search:struct", "arm": "e_relu_gate_pen", "is": "<", "value": 1.0})
    P.append({"measure": "share_per_question:random", "arm": "e_relu_gate_pen", "is": "<", "value": 0.2})
    return {"all": P}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--seeds", default=None)
    a = ap.parse_args()
    seeds = SEEDS if a.seeds is None else [int(s) for s in a.seeds.split(",")]
    rows_file = ROWS if a.seeds is None else HERE / "sp001_check_rows.jsonl"
    if not a.dry and a.seeds is None:
        from swarm import protocol
        if EXP not in protocol.experiments():
            protocol.register(dict(
                id=EXP, agent="sparse",
                question="With neurons that can be exactly silent and a small cost on activity, does each task fire only a small part "
                         "of a shared network, do tasks of one skill fire overlapping parts, and is compute per question lower than "
                         "separate networks?",
                hypothesis="tanh and a hard gate alone fire nearly every neuron on every question (tanh is never exactly 0, and the "
                           "gate is not driven off by the loss); ReLU alone fires about half; ReLU with a penalty on activity and a "
                           "gate fires under 20% per question and still keeps every task of the three-skill set. Tasks of the same skill "
                           "overlap more than tasks of different skills. But the shared network still costs more per question than "
                           "separate networks, because 6-input tasks are tiny: separate networks need under 1 hidden neuron each. "
                           "Training compute (failed sizes included on both sides) is lower for the shared network.",
                prediction=prediction(),
                arms={"a_tanh": "tanh hidden, task as bias row", "b_relu": "ReLU hidden, task as bias row",
                      "c_relu_pen": "ReLU + penalty 0.01 on activity", "d_gate": "tanh with hard gate per task (|tanh g|>0.1)",
                      "e_relu_gate_pen": "ReLU + hard gate + penalty 0.01 on gated activity + 0.003 on gate size",
                      "separate": "one small net per task, smallest hidden size that learns it, better of tanh and ReLU"},
                tasks=["struct: 11 logic on x0-2, 11 logic on x3-5, 10 arithmetic on both (6 inputs)", "random: 32 random 6-input tables"],
                representation="signed inputs (+1/-1), full truth table of 64 questions per task, cross-entropy, Adam",
                seeds=seeds, budget={"max_steps_per_size": 6000, "sizes": SIZES},
                command="taskset -c 1 .venv/bin/python growing_networks/work/sparse/sp001_arms.py",
                script="growing_networks/work/sparse/sp001_arms.py", components=protocol.component_versions(["experiment protocol", "verdict calculator"])))
    done = set()
    if rows_file.exists():
        done = {(r["kind"], r["seed"], r["arm"]) for r in map(json.loads, rows_file.read_text().splitlines())}
    for seed in seeds:
        for kind in KINDS:
            if (kind, seed, "e_relu_gate_pen") in done:
                continue
            t = time.time()
            rs = one(kind, seed)
            with open(rows_file, "a") as fh:
                for r in rs:
                    fh.write(json.dumps(r, default=float) + "\n")
            print("done", kind, seed, "%.0fs" % (time.time() - t), flush=True)
    rows = [json.loads(l) for l in rows_file.read_text().splitlines()]
    res = summarise(rows)
    (HERE / ("sp001_results.json" if a.seeds is None else "sp001_check_results.json")).write_text(json.dumps(res, default=float))
    med = lambda v: float(np.median([x for x in v if x is not None]))  # noqa: E731
    for kind in KINDS:
        print(f"\n== {kind} (medians over {len(seeds)} runs)")
        print(f"{'arm':<17}{'allkept':>8}{'H':>4}{'fire/q':>8}{'union':>7}{'core':>6}{'ovS':>6}{'ovD':>6}{'ch/q':>7}{'ho/q':>7}{'train':>9}{'search':>9}{'mem':>6}{'r_qc':>6}{'r_qh':>6}{'r_tr':>6}{'r_ts':>6}{'r_mem':>6}")
        for arm, A in res["arms"].items():
            g = lambda k: A.get(f"{k}:{kind}")  # noqa: E731
            if arm == "separate":
                print(f"{arm:<17}{'':>8}{'':>4}{'':>8}{'':>7}{'':>6}{'':>6}{'':>6}{med(g('q_charged')):7.1f}{med(g('q_honest')):7.1f}{med(g('train_final')):9.2g}{med(g('train_search')):9.2g}{med(g('params')):6.0f}")
                continue
            ovs = [x for x in g("overlap_core_same") if x is not None]
            ovd = [x for x in (g("overlap_core_diff") or []) if x is not None]
            print(f"{arm:<17}{sum(g('all_kept')):>6}/{len(g('all_kept'))}{med(g('hidden')):4.0f}{med(g('share_per_question')):8.3f}{med(g('share_union')):7.2f}{med(g('share_core')):6.2f}"
                  f"{(med(ovs) if ovs else float('nan')):6.2f}{(med(ovd) if ovd else float('nan')):6.2f}{med(g('q_charged')):7.1f}{med(g('q_honest')):7.1f}{med(g('train_final')):9.2g}{med(g('train_search')):9.2g}{med(g('memory')):6.0f}"
                  f"{med(g('ratio_q_charged')):6.2f}{med(g('ratio_q_honest')):6.2f}{med(g('ratio_train_final')):6.2f}{med(g('ratio_train_search')):6.2f}{med(g('ratio_memory')):6.2f}")
    if a.dry or a.seeds is not None:
        from swarm import protocol
        print(json.dumps(protocol.judge(prediction(), res))[:1500])
    else:
        from swarm import protocol
        e = protocol.report(EXP, res, agent="sparse")
        print("verdict", e["verdict"], json.dumps(e["judge"])[:1500])


if __name__ == "__main__":
    main()
