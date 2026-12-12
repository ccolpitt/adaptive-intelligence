"""ow006: freeze while there is room, open when full. A hybrid of the two rules.

Hidden nodes capped at the number the together arm needed (cap x1, as in ow002).
"hybrid": tasks are taught with freezing while the network is below its cap. Once it is
at the cap, a freezing lesson gets a short trial (200 steps); if the task is not learned,
every node is unfrozen and from then on the network is open with review when slipped
(tests every 10 steps), which is what ow002 showed keeps tasks at a fixed size.
Compared with freeze, review (test every 10) and mixed (2 lowest-accuracy old tasks) at
the same cap. 32 tasks, both families, seeds 600-609.

    taskset -c 0 .venv/bin/python growing_networks/work/open_weights/ow006_hybrid.py [--dry]
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import ow  # noqa: E402
import ow001_main as m  # noqa: E402

EXP = "ow006-freeze-then-open-at-cap"
SEEDS = list(range(600, 610))
N = 32


def run_hybrid(fam, n, seed, cap, max_steps=3000, trial=200):
    import numpy as np
    ow.FAILS.clear()
    trng = np.random.default_rng([seed, 1, n, 0 if fam == "random" else 1])
    Y = ow.make_tasks(fam, n, trng).T.copy()
    rng = np.random.default_rng([seed, 2, n])
    led = ow.Ledger()
    net = ow.Net(rng, led, n, cap=cap)
    opened_at = None
    P = {"test_every": 10}
    for i in range(n):
        net.add_output()
        if net.H == 0:
            net.add_node(Y, [i])
        if opened_at is None:
            ok = ow.phase(net, Y, i, "freeze", P, trial if net.H >= cap else max_steps)
            if ok is None and net.H >= cap:
                net.frozen[:] = False
                net.reset_adam()
                opened_at = i
                ow.phase(net, Y, i, "review", P, max_steps)
            else:
                ow.freeze_after(net, Y, i)
        else:
            ow.phase(net, Y, i, "review", P, max_steps)
    ow.prune(net, Y, range(n))
    right = net.correct(Y, range(n))
    return dict(kept=int((right == ow.NQ).sum()), hidden=net.H, compute=led.compute, memory=led.peak_mem,
                opened_at=opened_at)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    pred = {"all": [
        *[{"measure": f"kept:{f}", "arm": "hybrid", "is": ">=", "than_arm": "review"} for f in m.FAMS],
        *[{"measure": f"work:{f}", "arm": "hybrid", "is": "<", "than_arm": "review"} for f in m.FAMS],
        *[{"measure": f"kept:{f}", "arm": "hybrid", "is": ">", "than_arm": "freeze"} for f in m.FAMS],
    ]}
    if not a.dry:
        from swarm import protocol
        protocol.register(dict(
            id=EXP, agent="open-weights",
            question="At a fixed size, does 'freeze while there is room, open when full' keep as many tasks as "
                     "open weights with review, for less work?",
            hypothesis="Freezing is cheap while the network can grow (ow001); open weights keep tasks once it "
                       "cannot (ow002). Switching from one to the other when the network is full should keep the "
                       "tasks review keeps, for less work, and more tasks than freezing.",
            prediction=pred,
            arms={"freeze": "freeze, capped", "review": "open, review every 10 steps, capped",
                  "mixed_low": "open, new task + 2 lowest-accuracy old tasks per step, capped",
                  "hybrid": "freeze below the cap; at the cap a 200-step freezing trial, then unfreeze all and review"},
            tasks=[f"{f} x {N}" for f in m.FAMS], representation="signed (+1/-1), cross-entropy",
            seeds=SEEDS, budget={"max_steps_per_phase": 3000, "cap": "hidden nodes of together, same tasks and seed"},
            command="taskset -c 0 .venv/bin/python growing_networks/work/open_weights/ow006_hybrid.py",
            script="growing_networks/work/open_weights/ow006_hybrid.py",
            components=protocol.component_versions(["experiment protocol", "verdict calculator"]),
        ))
    res = {"arms": {}}
    rows = []
    for f in m.FAMS:
        for s in SEEDS:
            cap = ow.run("together", f, N, s)["hidden"]
            out = {"freeze": ow.run("freeze", f, N, s, {}, cap=cap),
                   "review": ow.run("review", f, N, s, {"test_every": 10}, cap=cap),
                   "mixed_low": ow.run("mixed", f, N, s, {"k": 2, "policy": "low"}, cap=cap),
                   "hybrid": run_hybrid(f, N, s, cap)}
            fr = out["freeze"]
            for arm, r in out.items():
                w = 0.6 * r["compute"] / fr["compute"] + 0.4 * r["memory"] / fr["memory"]
                d = res["arms"].setdefault(arm, {})
                for meas, v in (("kept", r["kept"]), ("work", w), ("hidden", r["hidden"]), ("compute", r["compute"]),
                                ("memory", r["memory"])):
                    d.setdefault(f"{meas}:{f}", []).append(v)
                rows.append({"family": f, "seed": s, "arm": arm, "cap": cap, "kept": r["kept"], "hidden": r["hidden"],
                             "compute": r["compute"], "memory": r["memory"], "work": w,
                             "opened_at": r.get("opened_at")})
            print("done", f, s, flush=True)
    (HERE / "ow006_rows.json").write_text(json.dumps(rows))
    (HERE / "ow006_results.json").write_text(json.dumps(res))
    med = statistics.median
    for f in m.FAMS:
        print(f"\n{f} tasks, 32 taught, hidden capped at the together count (medians of 10; work: freeze = 1)")
        print(f"{'arm':<11}{'all kept':>9}{'kept':>6}{'hidden':>8}{'compute':>11}{'memory':>8}{'work':>7}")
        for arm in ("freeze", "review", "mixed_low", "hybrid"):
            d = res["arms"][arm]
            print(f"{arm:<11}{sum(k == N for k in d['kept:' + f]):>5}/10 {med(d['kept:' + f]):>6g}{med(d['hidden:' + f]):>8g}"
                  f"{med(d['compute:' + f]):>11.3g}{med(d['memory:' + f]):>8g}{med(d['work:' + f]):>7.2f}")
    from swarm import protocol
    if a.dry:
        print(json.dumps(protocol.judge(pred, res)))
    else:
        e = protocol.report(EXP, res, agent="open-weights")
        print("verdict", e["verdict"], json.dumps(e["judge"]))


if __name__ == "__main__":
    main()
