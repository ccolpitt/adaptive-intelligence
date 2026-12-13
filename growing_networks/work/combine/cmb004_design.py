"""cmb004: two design changes to the shared-answer learner, and the break-even against separate networks.

    taskset -c 3 .venv/bin/python growing_networks/work/combine/cmb004_design.py [--dry]

cmb001 found the shared-answer learner needs about 2.5 times the hidden neurons of round four's per-task-answer design.
Two suspected reasons, both found on tuning seeds 100 to 102 (cmb_direct.py, pilot5.py):
  (1) a gate counts as 'truly off' when |tanh(G)| <= 0.5, which forbids a task from using a neuron lightly;
      the threshold 0.1 lets it (the neuron is still free when its gate is that small, 'off');
  (2) the round-four design lets every task's answer read the 5 question nodes and a constant directly; the shared
      answer neuron had no such path. 'direct' gives it 6 permanent extra columns, read through the same signed gates.
Arms (all: shared answer neuron, signed gate, open weights; size = hidden neurons teaching all tasks together
needed for the same design):
  base          threshold 0.5, no direct columns, mixed lessons (cmb001's shared_mixed)
  thr01         threshold 0.1, mixed lessons
  direct_thr01  threshold 0.1 plus direct columns, mixed lessons
  direct_nomix  the same without mixed lessons (forgetting reference)
  direct_freeze the same, freezing every node an old task uses
  sep_mixed     round four's per-task-answer design (ow.py, unchanged)
  separate_networks  one small network per task, summed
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
import cmb_direct as cd  # noqa: E402

EXP = "cmb004-direct-columns-and-threshold"
SEEDS = list(range(800, 810))
FAMS = ["random", "related"]
NS = [8, 16, 32]
SPEC = {"base": ("shared_mixed", {}), "thr01": ("shared_mixed", {"thr": 0.1}),
        "direct_thr01": ("shared_mixed", {"thr": 0.1, "direct": True}),
        "direct_nomix": ("shared_nomix", {"thr": 0.1, "direct": True}),
        "direct_freeze": ("freeze_used", {"thr": 0.1, "direct": True})}
ARMS = list(SPEC) + ["sep_mixed", "separate_networks"]
ROWS = HERE / "cmb004_rows.jsonl"
KEEP = ("arm", "family", "n", "seed", "kept", "hidden", "compute", "memory", "share_on", "per_answer", "fails", "cap")


def one(f, n, s):
    out = []
    for name, (arm, P) in SPEC.items():
        if name == "direct_nomix" or name == "direct_freeze":
            cap = capmap[(P.get("direct"), P.get("thr"))]
        else:
            tog = cd.run("together", f, n, s, P=P)
            cap = tog["hidden"]
            capmap[(P.get("direct"), P.get("thr"))] = cap
        r = cd.run(arm, f, n, s, P=P, cap=cap)
        r["arm"], r["cap"] = name, cap
        out.append(r)
    stog = cd.ow.run("together", f, n, s)
    r = cd.run_sep("mixed", f, n, s, cap=stog["hidden"], P={"k": 2, "policy": "low"})
    r["arm"], r["cap"] = "sep_mixed", stog["hidden"]
    out.append(r)
    r = cd.run_separate_networks(f, n, s)
    r["cap"] = None
    out.append(r)
    return out


capmap = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    pred = {"all": [
        *[{"measure": f"hidden:{f}:{n}", "arm": "direct_thr01", "is": "<", "than_arm": "base"} for f in FAMS for n in (16, 32)],
        *[{"measure": f"kept:{f}:{n}", "arm": "direct_thr01", "is": ">=", "value": n} for f in FAMS for n in (16, 32)],
        *[{"measure": f"memory:{f}:32", "arm": "direct_thr01", "is": "<", "than_arm": "separate_networks"} for f in FAMS],
        *[{"measure": f"compute:{f}:32", "arm": "direct_thr01", "is": "<", "than_arm": "separate_networks"} for f in FAMS],
    ]}
    from swarm import protocol
    if not a.dry and EXP not in protocol.experiments():
        protocol.register(dict(
            id=EXP, agent="combine",
            question="Is the shared-answer learner's extra size caused by the 0.5 'truly off' threshold and by the missing "
                     "direct path from the question to the answer, and with both fixed does one shared network cost less "
                     "than separate networks?",
            hypothesis="Tuning seeds 100 to 102 showed threshold 0.1 plus direct columns lowers the size needed at 16 random "
                       "tasks from 20 to about 10 hidden neurons. With that, the shared network should keep every task, "
                       "end smaller than the base design, and cost less memory AND less compute than separate networks at "
                       "32 tasks. The compute part is the doubtful one; it is refuted if the shared network's compute is not "
                       "below separate networks' at the median.",
            prediction=pred,
            arms={k: f"{v[0]} {v[1]}" for k, v in SPEC.items()} | {"sep_mixed": "round four per-task answer, mixed lessons",
                                                                   "separate_networks": "one small network per task"},
            tasks=[f"{f} x {n}" for f in FAMS for n in NS],
            representation="signed inputs, 5-input truth tables, shared answer with signed gate",
            seeds=SEEDS, budget={"max_steps_per_phase": 3000},
            command="taskset -c 3 .venv/bin/python growing_networks/work/combine/cmb004_design.py",
            script="growing_networks/work/combine/cmb004_design.py",
            components=protocol.component_versions(["experiment protocol", "verdict calculator"])))
    done = set()
    if ROWS.exists():
        done = {(r["family"], r["n"], r["seed"]) for r in map(json.loads, ROWS.read_text().splitlines())
                if r["arm"] == "separate_networks"}
    for n in NS:
        for f in FAMS:
            for s in SEEDS:
                if (f, n, s) in done:
                    continue
                with open(ROWS, "a") as fh:
                    for r in one(f, n, s):
                        fh.write(json.dumps({k: r.get(k) for k in KEEP}, default=float) + "\n")
                print("done", f, n, s, flush=True)
    rows = [json.loads(l) for l in ROWS.read_text().splitlines()]
    by = {(r["family"], r["n"], r["seed"], r["arm"]): r for r in rows}
    res = {"arms": {k: {} for k in ARMS}}
    for r in rows:
        f, n, s = r["family"], r["n"], r["seed"]
        sep = by[(f, n, s, "separate_networks")]
        ctl = by[(f, n, s, "sep_mixed")]
        d = res["arms"][r["arm"]]
        for m, v in (("kept", r["kept"]), ("hidden", r["hidden"]), ("compute", r["compute"]), ("memory", r["memory"]),
                     ("per_answer", r["per_answer"]),
                     ("work_vs_separate", 0.6 * r["compute"] / sep["compute"] + 0.4 * r["memory"] / sep["memory"]),
                     ("work_vs_sep_mixed", 0.6 * r["compute"] / ctl["compute"] + 0.4 * r["memory"] / ctl["memory"])):
            d.setdefault(f"{m}:{f}:{n}", []).append(v)
    (HERE / "cmb004_results.json").write_text(json.dumps(res))
    med = statistics.median
    print(f"{'family':<8}{'n':>4}{'arm':>19}{'all kept':>9}{'kept':>6}{'hidden':>7}{'compute':>10}{'memory':>8}{'work/sep_mixed':>15}{'work/separate':>14}{'ops/answer':>11}")
    for f in FAMS:
        for n in NS:
            for k in ARMS:
                d = res["arms"][k]
                kk = f"{f}:{n}"
                print(f"{f:<8}{n:>4}{k:>19}{sum(x == n for x in d['kept:' + kk]):>6}/10{med(d['kept:' + kk]):>6g}"
                      f"{med(d['hidden:' + kk]):>7g}{med(d['compute:' + kk]):>10.3g}{med(d['memory:' + kk]):>8g}"
                      f"{med(d['work_vs_sep_mixed:' + kk]):>15.2f}{med(d['work_vs_separate:' + kk]):>14.2f}{med(d['per_answer:' + kk]):>11.3g}")
    if a.dry:
        print(json.dumps(protocol.judge(pred, res)))
    else:
        e = protocol.report(EXP, res, agent="combine")
        print("verdict", e["verdict"], json.dumps(e["judge"]))


if __name__ == "__main__":
    main()
