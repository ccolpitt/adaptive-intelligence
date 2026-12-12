"""t009: along the bridge from two terms to four, does mastering a rung make the next one cheaper?

Rungs B1..B4 of bridge.py (27, 243, 486, 432 questions; B5 is defined but too large for this budget).
One network, 25 one-per-value inputs, two layers of 32 hidden nodes, 13 answer nodes, Adam step 0.003,
strengths start normal(0, 0.5). Training uses every question that is NOT held back; mastery = all of
those right. Held-back questions (all-times expressions, and a fixed 10% scatter) are scored but never trained.

Arms:
  scratch  a fresh network per rung
  carried  ONE network taught B1, then B2 (continuing from B1's strengths), then B3, then B4;
           the optimiser's running averages restart at each rung
Measures per seed and rung: steps to mastery (None if not within the cap), score on the held-back
all-times questions, score on the held-back scatter questions; for carried: share of the EARLIER rungs'
training questions still right after the last rung (forgetting).
Seeds 20, 21, 22 (pilot seeds 100, 101 were used for the step size, see notes.md).
Run: python growing_networks/work/tasks/t009_bridge_cost.py
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import bridge  # noqa: E402
import fastnet  # noqa: E402
from swarm import protocol  # noqa: E402

EXPERIMENT_ID = "t009-bridge-cost"
SEEDS = [20, 21, 22]
RUNGS = ["B1", "B2", "B3", "B4"]
CAP = {"B1": 20000, "B2": 40000, "B3": 60000, "B4": 60000}
HIDDEN, RATE = [32, 32], 0.003


def data():
    d = {}
    for r in RUNGS:
        b = bridge.build(r)
        h = b["held"]
        d[r] = dict(xt=b["x"][~h], yt=b["y"][~h], xh=b["x"][h & b["times"]], yh=b["y"][h & b["times"]],
                    xs=b["x"][h & ~b["times"]], ys=b["y"][h & ~b["times"]])
    return d


def teach(net, D, cap):
    st, _ = fastnet.train(net, D["xt"], D["yt"], RATE, cap, opt="adam", check_every=50)
    sc = lambda x, y: float(net.ok(x, y).mean()) if len(x) else None
    return st, sc(D["xh"], D["yh"]), sc(D["xs"], D["ys"])


def main():
    prediction = {"all": [
        # Pilot (seed 100, not in SEEDS) showed the opposite of the first guess: carrying did NOT make the next rung cheaper.
        # B2 after B1 costs at least 0.8 times what B2 costs from scratch
        {"measure": "steps_B2", "arm": "carried", "is": ">=", "than_arm": "scratch", "times": 0.8},
        # B3 after B1, B2 costs at least as much as from scratch (in the pilot it was not mastered in 60,000 steps)
        {"measure": "steps_B3", "arm": "carried", "is": ">=", "than_arm": "scratch", "times": 1.0},
        # B2 and B4 are mastered by the carried network
        {"measure": "mastered_B2", "arm": "carried", "is": ">=", "value": 1.0, "stat": "mean"},
        {"measure": "mastered_B4", "arm": "carried", "is": ">=", "value": 1.0, "stat": "mean"},
        # skipping B2 (B1 then B3) is cheaper at B3 than going through B2
        {"measure": "steps_B3", "arm": "skip_b2", "is": "<", "than_arm": "carried", "times": 1.0},
        # held-back all-times questions of B3 are NOT answered right (the rule 'times, twice' is not carried)
        {"measure": "heldout_times_B3", "arm": "scratch", "is": "<=", "value": 0.7, "stat": "mean"},
    ]}
    dry = "--dry" in sys.argv
    if not dry:
        protocol.register(dict(
            id=EXPERIMENT_ID, agent="tasks",
            question="On the bridge from two-term expressions to four-term expressions with brackets, does mastering each rung make the next one cheaper?",
            hypothesis="Yes: the inner expression is shared by every rung, so a network that has mastered the rung below needs "
                       "fewer steps; the rule 'multiply twice' on held-back expressions is not carried.",
            prediction=prediction,
            arms={"scratch": "fresh network per rung", "carried": "one network, rungs in order, same network continues", "skip_b2": "B1, then B3, then B4 (B2 skipped)"},
            tasks=["bridge B1", "bridge B2", "bridge B3", "bridge B4"], representation="one_hot (25 inputs)", seeds=SEEDS,
            budget={"hidden": HIDDEN, "rate": RATE, "caps": CAP},
            command=".venv/bin/python growing_networks/work/tasks/t009_bridge_cost.py",
            script="growing_networks/work/tasks/t009_bridge_cost.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
        ))
    D = data()
    SKIP = ["B1", "B3", "B4"]
    res = {"arms": {"scratch": {}, "carried": {}, "skip_b2": {}}}
    for arm in res["arms"]:
        for r in RUNGS:
            if arm == "skip_b2" and r == "B2":
                continue
            for m in ("steps", "mastered", "heldout_times", "heldout_scatter"):
                res["arms"][arm][f"{m}_{r}"] = []
    res["arms"]["carried"]["kept_earlier"] = []
    t0 = time.time()
    for s in SEEDS:
        net = fastnet.Net(bridge.N_IN, HIDDEN, len(bridge.VALUES), np.random.default_rng(s), 0.5)
        for r in RUNGS:
            st, ht, hs = teach(net, D[r], CAP[r])
            A = res["arms"]["carried"]
            A[f"steps_{r}"].append(st); A[f"mastered_{r}"].append(int(st is not None))
            A[f"heldout_times_{r}"].append(ht); A[f"heldout_scatter_{r}"].append(hs)
            print(f"seed {s} carried {r} steps {st} heldout times {ht} scatter {hs} {time.time()-t0:.0f}s", flush=True)
        kept = np.mean([net.ok(D[r]["xt"], D[r]["yt"]).mean() for r in RUNGS[:-1]])
        res["arms"]["carried"]["kept_earlier"].append(float(kept))
        net = fastnet.Net(bridge.N_IN, HIDDEN, len(bridge.VALUES), np.random.default_rng(s), 0.5)
        for r in SKIP:
            st, ht, hs = teach(net, D[r], CAP[r])
            A = res["arms"]["skip_b2"]
            A[f"steps_{r}"].append(st); A[f"mastered_{r}"].append(int(st is not None))
            A[f"heldout_times_{r}"].append(ht); A[f"heldout_scatter_{r}"].append(hs)
            print(f"seed {s} skip_b2 {r} steps {st} {time.time()-t0:.0f}s", flush=True)
        for r in RUNGS:
            net = fastnet.Net(bridge.N_IN, HIDDEN, len(bridge.VALUES), np.random.default_rng(s + 1000), 0.5)
            st, ht, hs = teach(net, D[r], CAP[r])
            A = res["arms"]["scratch"]
            A[f"steps_{r}"].append(st); A[f"mastered_{r}"].append(int(st is not None))
            A[f"heldout_times_{r}"].append(ht); A[f"heldout_scatter_{r}"].append(hs)
            print(f"seed {s} scratch {r} steps {st} heldout times {ht} scatter {hs} {time.time()-t0:.0f}s", flush=True)
        (HERE / "t009_partial.json").write_text(json.dumps(res))
    judged = protocol.judge(prediction, res)
    print("verdict:", judged["verdict"])
    lines = []
    for arm in res["arms"]:
        for r in RUNGS:
            if arm == "skip_b2" and r == "B2":
                continue
            a = res["arms"][arm]
            lines.append(f"{arm:<8}{r}  steps {a[f'steps_{r}']}  mastered {sum(a[f'mastered_{r}'])}/{len(SEEDS)}  "
                         f"held-back times {a[f'heldout_times_{r}']}  held-back scatter {a[f'heldout_scatter_{r}']}")
    lines.append(f"carried: share of earlier rungs still right after B4: {res['arms']['carried']['kept_earlier']}")
    (HERE / "t009_table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if not dry:
        protocol.report(EXPERIMENT_ID, res, notes="table t009_table.txt")


if __name__ == "__main__":
    main()
