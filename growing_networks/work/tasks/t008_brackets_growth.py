"""t008: brackets, with a growth rule in place of a fixed network.

Rule (a plain-Python stand-in for the shape of `growth`'s gr005 'aligned node'; not their code):
  start with 4 hidden nodes in one layer; train in rounds of 500 steps (Adam, step 0.01, running averages
  restart each round). WHEN the error fell by less than 3% over the last 1,000 steps (two rounds) AND the
  questions are not all right, DO add one hidden node: among 24 random candidates (incoming strengths normal(0,1))
  take the one whose output has the largest summed |correlation| with the remaining error of the 12 answer nodes;
  its outgoing strengths are 0.1 times the sign of that correlation (so it reduces the error); bias 0.
Cap 200 hidden nodes, 80,000 steps. Seeds 10..14 (the same as t007; the fixed-size arm there is adam_wide).
Measures: mastered, hidden nodes at the end (or at the cap), steps, examples (steps x 486), hidden nodes at first mastery.
Each mastered network is rebuilt as a core Network and scored by the core evaluator.
Arms: grow_aligned (above) and grow_random (same rule, the candidate is the first random draw, outgoing strengths normal(0, 0.1)).
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from common import *  # noqa: E402,F401,F403
import fastnet  # noqa: E402
import ladder_v1 as L  # noqa: E402
from t005_ladder_difficulty import Rep  # noqa: E402
from swarm import protocol  # noqa: E402

EXPERIMENT_ID = "t008-brackets-growth"
SEEDS = list(range(10, 15))
CAP_H, CAP_STEPS, ROUND, RATE, START = 200, 80000, 500, 0.01, 4


def add_node(net, x, y, rng, aligned):
    h = net.sizes[1]
    out = net.forward(x)[-1]
    resid = y - out
    if aligned:
        best, bw, bsign = -1, None, None
        for _ in range(24):
            w = rng.normal(0, 1, x.shape[1])
            o = np.tanh(x @ w)
            oc = o - o.mean()
            cors = (oc[:, None] * (resid - resid.mean(0))).sum(0) / (np.linalg.norm(oc) * np.linalg.norm(resid - resid.mean(0), axis=0) + 1e-12)
            sc = np.abs(cors).sum()
            if sc > best:
                best, bw, bsign = sc, w, np.sign(cors)
        w_in, w_out = bw, 0.1 * bsign
    else:
        w_in, w_out = rng.normal(0, 1, x.shape[1]), rng.normal(0, 0.1, resid.shape[1])
    net.sizes[1] = h + 1
    net.W[(0, 1)] = np.concatenate([net.W[(0, 1)], w_in[:, None]], 1)
    net.mask[(0, 1)] = np.ones_like(net.W[(0, 1)])
    net.b[1] = np.append(net.b[1], 0.0)
    net.W[(1, 2)] = np.concatenate([net.W[(1, 2)], w_out[None, :]], 0)
    net.mask[(1, 2)] = np.ones_like(net.W[(1, 2)])


def grow_run(seed, aligned, x, y):
    rng = np.random.default_rng(seed)
    net = fastnet.Net(x.shape[1], [START], y.shape[1], rng, 0.5)
    losses, steps, adds = [], 0, []
    while steps < CAP_STEPS:
        st, _ = fastnet.train(net, x, y, RATE, ROUND, opt="adam", check_every=25)
        if st is not None:
            return net, steps + st, True, adds
        steps += ROUND
        losses.append(net.loss_grads(x, y)[0])
        if len(losses) >= 3 and net.sizes[1] < CAP_H:
            if (losses[-3] - losses[-1]) / max(losses[-3], 1e-9) < 0.03:
                add_node(net, x, y, rng, aligned)
                adds.append(steps)
                losses = losses[-1:]
    return net, steps, False, adds


def main():
    arms = {"grow_aligned": True, "grow_random": False}
    prediction = {"all": [
        {"measure": "mastered", "arm": "grow_aligned", "is": ">=", "value": 0.8, "stat": "mean"},
        # fewer hidden nodes than the 128 that the fixed network was given in t007
        {"measure": "hidden", "arm": "grow_aligned", "is": "<=", "value": 100, "stat": "median"},
        # aligned start is not worse than random start in nodes
        {"measure": "hidden", "arm": "grow_aligned", "is": "<=", "than_arm": "grow_random", "times": 1.0},
    ]}
    dry = "--dry" in sys.argv
    if not dry:
        protocol.register(dict(
            id=EXPERIMENT_ID, agent="tasks",
            question="Does a rule that adds a hidden node when learning stalls master the bracket questions, and with how many nodes?",
            hypothesis="Growing when stalled, with the new node aligned to the remaining error, masters all 486 bracket questions with fewer than 100 hidden nodes.",
            prediction=prediction, arms={"grow_aligned": "aligned candidate node", "grow_random": "random new node"},
            tasks=["e_brackets"], representation="one_hot", seeds=SEEDS,
            budget={"max_hidden": CAP_H, "max_steps": CAP_STEPS, "round": ROUND, "rate": RATE},
            command=".venv/bin/python growing_networks/work/tasks/t008_brackets_growth.py",
            script="growing_networks/work/tasks/t008_brackets_growth.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
        ))
    task = L.BRACKETS
    rep = Rep(task, "one_hot")
    x, y = rep.inputs(task), rep.targets(task)
    res = {"arms": {a: {"mastered": [], "hidden": [], "steps": [], "examples": [], "core_checked": []} for a in arms}}
    t0 = time.time()
    for s in SEEDS:
        for a, al in arms.items():
            net, steps, ok, adds = grow_run(s, al, x, y)
            r = res["arms"][a]
            r["mastered"].append(int(ok)); r["hidden"].append(net.sizes[1]); r["steps"].append(steps if ok else None)
            r["examples"].append(steps * len(x) if ok else None)
            r["core_checked"].append(bool(evaluator.score(net.to_core(), task, rep)["mastered"]) if ok else None)
            print(f"seed {s} {a} mastered {ok} hidden {net.sizes[1]} steps {steps} share {net.ok(x, y).mean():.3f} {time.time()-t0:.0f}s", flush=True)
        (HERE / "t008_partial.json").write_text(json.dumps(res))
    judged = protocol.judge(prediction, res)
    print("verdict:", judged["verdict"])
    lines = [f"{a:<13} mastered {sum(r['mastered'])}/5 hidden {r['hidden']} steps {r['steps']} core agrees {r['core_checked']}" for a, r in res["arms"].items()]
    (HERE / "t008_table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if not dry:
        protocol.report(EXPERIMENT_ID, res, notes="table t008_table.txt")


if __name__ == "__main__":
    main()
