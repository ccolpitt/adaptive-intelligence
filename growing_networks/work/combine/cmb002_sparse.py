"""cmb002: do tasks touch only a few neurons, and do sparse gates protect old tasks without mixed lessons?

    taskset -c 3 .venv/bin/python growing_networks/work/combine/cmb002_sparse.py [--dry]

Same network and fixed size rule as cmb001 (size = hidden nodes that teaching all tasks together needed).
Arms (all: one shared answer neuron, signed gate, open weights):
  mixed          mixed lessons, no cut (cmb001's shared_mixed)
  nomix          no mixed lessons, no cut (forgetting reference)
  cut_nomix      no mixed lessons; after each task, switch off in ITS gate row every node it does not need
                 (least ablation effect first, kept only if the task stays all right). Weights stay open.
                 A switched-off node gets no correction from that task, so later tasks that change it cannot
                 hurt it. This is the "natural protection" idea of the brief.
  cut_mixed      mixed lessons plus the same cut
  pen003, pen010 mixed lessons plus a penalty (0.03 / 0.1) x mean |gate| pushing gates to zero
Also, for every finished 'mixed' run that kept all tasks, the fewest nodes each task needs (cut afterwards).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import cmb  # noqa: E402

EXP = "cmb002-sparse-gates-protect"
SEEDS = list(range(600, 610))
FAMS = ["random", "related"]
NS = [16, 32]
ARMS = {"mixed": ("shared_mixed", {}), "nomix": ("shared_nomix", {}), "cut_nomix": ("cut_nomix", {}),
        "cut_mixed": ("cut_mixed", {}), "pen003": ("shared_mixed", {"lam": 0.03}),
        "pen010": ("shared_mixed", {"lam": 0.1})}
ROWS = HERE / "cmb002_rows.jsonl"


def min_nodes(net, Y, n):
    """for each task, the fewest nodes it can use and still be all right (greedy cut, least effect first)."""
    out = []
    for t in range(n):
        G0 = net.G[t].copy()
        eff = net.ablate(Y, [t])[:, 0]
        for j in np.argsort(eff, kind="stable"):
            if abs(np.tanh(net.G[t, j])) <= 0.5:
                continue
            old = net.G[t, j]
            net.G[t, j] = 0.0
            if net.correct(Y, [t])[0] < cmb.NQ:
                net.G[t, j] = old
        out.append(int((np.abs(np.tanh(net.G[t])) > 0.5).sum()))
        net.G[t] = G0
    return out


def one(f, n, s):
    rows = []
    tog = cmb.run("together", f, n, s)
    cap = tog["hidden"]
    for name, (arm, P) in ARMS.items():
        r = cmb.run(arm, f, n, s, P=P, cap=cap)
        row = {k: r[k] for k in ("kept", "hidden", "compute", "memory", "share_on", "per_answer", "fails")}
        row.update(arm=name, family=f, n=n, seed=s, cap=cap)
        if name == "mixed" and r["kept"] == n:
            mn = min_nodes(r["net"], r["Y"], n)
            row["min_nodes_mean"] = float(np.mean(mn))
            row["min_nodes_max"] = int(max(mn))
            row["on_nodes_mean"] = r["nodes_per_task"]
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    pred = {"all": [
        *[{"measure": f"kept:{f}:{n}", "arm": "cut_nomix", "is": ">", "than_arm": "nomix"} for f in FAMS for n in NS],
        *[{"measure": f"kept:{f}:16", "arm": "cut_nomix", "is": ">=", "value": 16} for f in FAMS],
        *[{"measure": f"per_answer:{f}:{n}", "arm": "cut_mixed", "is": "<", "than_arm": "mixed"} for f in FAMS for n in NS],
    ]}
    from swarm import protocol
    if not a.dry and EXP not in protocol.experiments():
        protocol.register(dict(
            id=EXP, agent="combine",
            question="After each task, if its gate row switches off every node it does not need, do old tasks survive "
                     "without mixed lessons, and does a task then touch few neurons?",
            hypothesis="A node that is off for a task gets no correction from it, and a later task that changes the "
                       "node cannot hurt a task that has it off. If tasks need few nodes, cutting should protect old "
                       "tasks at least partly and lower the operations per answer. Refuted if the cut without lessons "
                       "keeps no more tasks than no cut, or does not keep every task at 16 tasks, or cutting does not "
                       "reduce operations per answer.",
            prediction=pred,
            arms={k: f"{v[0]} {v[1]}" for k, v in ARMS.items()},
            tasks=[f"{f} x {n}" for f in FAMS for n in NS],
            representation="signed inputs, 5-input truth tables, shared answer with signed gate",
            seeds=SEEDS, budget={"max_steps_per_phase": 3000},
            command="taskset -c 3 .venv/bin/python growing_networks/work/combine/cmb002_sparse.py",
            script="growing_networks/work/combine/cmb002_sparse.py",
            components=protocol.component_versions(["experiment protocol", "verdict calculator"])))
    done = set()
    if ROWS.exists():
        done = {(r["family"], r["n"], r["seed"]) for r in map(json.loads, ROWS.read_text().splitlines())
                if r["arm"] == "pen010"}
    for n in NS:
        for f in FAMS:
            for s in SEEDS:
                if (f, n, s) in done:
                    continue
                with open(ROWS, "a") as fh:
                    for r in one(f, n, s):
                        fh.write(json.dumps(r, default=float) + "\n")
                print("done", f, n, s, flush=True)
    rows = [json.loads(l) for l in ROWS.read_text().splitlines()]
    res = {"arms": {k: {} for k in ARMS}}
    for r in rows:
        d = res["arms"][r["arm"]]
        for m in ("kept", "hidden", "compute", "memory", "share_on", "per_answer"):
            d.setdefault(f"{m}:{r['family']}:{r['n']}", []).append(r[m])
        for m in ("min_nodes_mean", "on_nodes_mean"):
            if m in r:
                d.setdefault(f"{m}:{r['family']}:{r['n']}", []).append(r[m])
    (HERE / "cmb002_results.json").write_text(json.dumps(res))
    med = statistics.median
    print(f"{'family':<8}{'n':>4}{'arm':>11}{'all kept':>9}{'kept':>6}{'cap':>5}{'compute':>10}{'memory':>8}{'share on':>9}{'ops/answer':>11}")
    for f in FAMS:
        for n in NS:
            for k in ARMS:
                d = res["arms"][k]
                kk = f"{f}:{n}"
                print(f"{f:<8}{n:>4}{k:>11}{sum(x == n for x in d['kept:' + kk]):>6}/10{med(d['kept:' + kk]):>6g}"
                      f"{med(d['hidden:' + kk]):>5g}{med(d['compute:' + kk]):>10.3g}{med(d['memory:' + kk]):>8g}"
                      f"{med(d['share_on:' + kk]):>9.2f}{med(d['per_answer:' + kk]):>11.3g}")
            m = res["arms"]["mixed"]
            if f"min_nodes_mean:{f}:{n}" in m:
                print(f"   fewest nodes a task needs (mixed arm, runs that kept all): median of run means "
                      f"{med(m[f'min_nodes_mean:{f}:{n}']):.1f} of {med(m[f'hidden:{f}:{n}']):g} hidden; "
                      f"nodes on before the cut {med(m[f'on_nodes_mean:{f}:{n}']):.1f}")
    if a.dry:
        print(json.dumps(protocol.judge(pred, res)))
    else:
        e = protocol.report(EXP, res, agent="combine")
        print("verdict", e["verdict"], json.dumps(e["judge"]))


if __name__ == "__main__":
    main()
