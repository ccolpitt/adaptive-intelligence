"""cmb001: the combined learner against its controls, at a fixed size, 8 / 16 / 32 tasks.

Reproduce (about 40 minutes on one core):
    taskset -c 3 .venv/bin/python growing_networks/work/combine/cmb001_main.py        # resumable
    taskset -c 3 .venv/bin/python growing_networks/work/combine/cmb001_main.py --dry  # table + verdict, no record

Arms (all on the same tasks; 'size fixed' = the hidden-node count that teaching all tasks together needed
for THAT architecture on the same tasks and seed):
  shared_mixed   one shared answer neuron, signed gate, open weights, mixed lessons (new task + the 2 old tasks
                 with the lowest accuracy at the last test, tests every 10 steps)         <- the combined learner
  sep_mixed      round four's result, unchanged code (ow.py): an answer neuron per task, open weights, same lessons
  gate_frozen    shared answer neuron, signed gate; old tasks' gate rows fixed, weights open, mixed lessons
  freeze_used    shared answer neuron, signed gate; after each task, the nodes it uses and its gate row are frozen
  shared_nomix   shared answer neuron, signed gate, open weights, NO mixed lessons (the forgetting reference)
  together       shared answer neuron, signed gate, all tasks taught together (the mark to beat)
  separate_networks  every task learned by its own small network, summed (the break-even reference)
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import cmb  # noqa: E402

EXP = "cmb001-shared-answer-fixed-size"
SEEDS = list(range(500, 510))
FAMS = ["random", "related"]
NS = [8, 16, 32]
ARMS = ["shared_mixed", "sep_mixed", "gate_frozen", "freeze_used", "shared_nomix", "together", "separate_networks"]
ROWS = HERE / "cmb001_rows.jsonl"
KEEP = ("arm", "family", "n", "seed", "kept", "hidden", "compute", "memory", "steps", "share_on", "nodes_per_task",
        "per_answer", "fails", "cap")


def one(f, n, s):
    out = {}
    tog = cmb.run("together", f, n, s)
    cap = tog["hidden"]
    tog["cap"] = cap
    out["together"] = tog
    for arm in ("shared_mixed", "gate_frozen", "freeze_used", "shared_nomix"):
        r = cmb.run(arm, f, n, s, cap=cap)
        r["cap"] = cap
        out[arm] = r
    stog = cmb.ow.run("together", f, n, s)
    scap = stog["hidden"]
    r = cmb.run_sep("mixed", f, n, s, cap=scap, P={"k": 2, "policy": "low"})
    r["arm"] = "sep_mixed"
    r["cap"] = scap
    out["sep_mixed"] = r
    r = cmb.run_separate_networks(f, n, s)
    r["cap"] = None
    out["separate_networks"] = r
    return out


def load():
    rows = []
    if ROWS.exists():
        rows = [json.loads(l) for l in ROWS.read_text().splitlines() if l.strip()]
    return rows


def results_from(rows):
    res = {"arms": {a: {} for a in ARMS}}
    by = {(r["family"], r["n"], r["seed"], r["arm"]): r for r in rows}
    for f in FAMS:
        for n in NS:
            for s in SEEDS:
                if (f, n, s, "sep_mixed") not in by or (f, n, s, "separate_networks") not in by:
                    continue
                ref = by[(f, n, s, "sep_mixed")]
                sep = by[(f, n, s, "separate_networks")]
                for a in ARMS:
                    r = by.get((f, n, s, a))
                    if r is None:
                        continue
                    d = res["arms"][a]
                    work_ctl = 0.6 * r["compute"] / ref["compute"] + 0.4 * r["memory"] / ref["memory"]
                    work_sep = 0.6 * r["compute"] / sep["compute"] + 0.4 * r["memory"] / sep["memory"]
                    for meas, v in (("kept", r["kept"]), ("hidden", r["hidden"]), ("compute", r["compute"]),
                                    ("memory", r["memory"]), ("work_vs_sep_mixed", work_ctl),
                                    ("work_vs_separate", work_sep), ("share_on", r.get("share_on")),
                                    ("per_answer", r.get("per_answer"))):
                        if v is not None:
                            d.setdefault(f"{meas}:{f}:{n}", []).append(v)
    return res


def table(res):
    med = statistics.median
    lines = [f"{'family':<8}{'tasks':>6}{'arm':>19}{'all kept':>9}{'kept':>6}{'hidden':>7}{'compute':>10}{'memory':>8}"
             f"{'work/sep_mixed':>15}{'work/separate':>14}{'share on':>9}{'ops/answer':>11}"]
    for f in FAMS:
        for n in NS:
            for a in ARMS:
                d = res["arms"][a]
                k = f"{f}:{n}"
                if f"kept:{k}" not in d:
                    continue
                so = d.get(f"share_on:{k}")
                pa = d.get(f"per_answer:{k}")
                lines.append(f"{f:<8}{n:>6}{a:>19}{sum(x == n for x in d['kept:' + k]):>6}/{len(d['kept:' + k])}"
                             f"{med(d['kept:' + k]):>6g}{med(d['hidden:' + k]):>7g}{med(d['compute:' + k]):>10.3g}"
                             f"{med(d['memory:' + k]):>8g}{med(d['work_vs_sep_mixed:' + k]):>15.2f}"
                             f"{med(d['work_vs_separate:' + k]):>14.2f}{(med(so) if so else float('nan')):>9.2f}"
                             f"{(med(pa) if pa else float('nan')):>11.3g}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    pred = {"all": [
        *[{"measure": f"kept:{f}:{n}", "arm": "shared_mixed", "is": ">=", "value": n} for f in FAMS for n in (16, 32)],
        *[{"measure": f"kept:{f}:32", "arm": "shared_mixed", "is": ">", "than_arm": "freeze_used"} for f in FAMS],
        *[{"measure": f"kept:{f}:32", "arm": "shared_mixed", "is": ">", "than_arm": "shared_nomix"} for f in FAMS],
        *[{"measure": f"compute:{f}:32", "arm": "shared_mixed", "is": "<", "than_arm": "separate_networks"} for f in FAMS],
    ]}
    if not a.dry:
        from swarm import protocol
        if EXP not in protocol.experiments():
            protocol.register(dict(
                id=EXP, agent="combine",
                question="With one shared answer neuron, a signed gate, open weights and mixed lessons, at a fixed "
                         "size, does one network keep every task taught one after another, and does it cost less "
                         "than separate networks?",
                hypothesis="Round four showed mixed lessons keep 32 tasks at a fixed size with an answer neuron per "
                           "task, and that a signed gate lets one answer neuron serve many tasks. Putting them "
                           "together should keep all tasks at 16 and 32 tasks, beat freezing and no-lessons at 32, "
                           "and cost less compute than separate networks at 32 tasks (switched-off nodes cost "
                           "nothing). Refuted if the combined learner keeps fewer than all tasks at the median, "
                           "or does not beat freezing/no-lessons, or costs more compute than separate networks.",
                prediction=pred,
                arms={"shared_mixed": "shared answer, signed gate, open weights, mixed lessons",
                      "sep_mixed": "answer per task, open weights, mixed lessons (round four control)",
                      "gate_frozen": "shared answer; old gate rows fixed; weights open; mixed lessons",
                      "freeze_used": "shared answer; nodes an old task uses are frozen",
                      "shared_nomix": "shared answer; open weights; no mixed lessons",
                      "together": "shared answer; all tasks together (mark to beat; sets the size)",
                      "separate_networks": "one small network per task, summed"},
                tasks=[f"{f} x {n}" for f in FAMS for n in NS], representation="signed (+1/-1) inputs, cross-entropy, "
                "5-input truth tables (32 questions each), task named by a learned gate row (one-hot task number)",
                seeds=SEEDS, budget={"max_steps_per_phase": 3000},
                command="taskset -c 3 .venv/bin/python growing_networks/work/combine/cmb001_main.py",
                script="growing_networks/work/combine/cmb001_main.py",
                components=protocol.component_versions(["experiment protocol", "verdict calculator"]),
            ))
    done = {(r["family"], r["n"], r["seed"]) for r in load() if r["arm"] == "separate_networks"}
    if not a.dry or True:
        for n in NS:
            for f in FAMS:
                for s in SEEDS:
                    if (f, n, s) in done:
                        continue
                    out = one(f, n, s)
                    with open(ROWS, "a") as fh:
                        for arm, r in out.items():
                            fh.write(json.dumps({k: r.get(k) for k in KEEP}, default=float) + "\n")
                print("done", f, n, s, flush=True)
    res = results_from(load())
    (HERE / "cmb001_results.json").write_text(json.dumps(res))
    print(table(res))
    from swarm import protocol
    if a.dry:
        print(json.dumps(protocol.judge(pred, res)))
    else:
        e = protocol.report(EXP, res, agent="combine")
        print("verdict", e["verdict"], json.dumps(e["judge"]))


if __name__ == "__main__":
    main()
