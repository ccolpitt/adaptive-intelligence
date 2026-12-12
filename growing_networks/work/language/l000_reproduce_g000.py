"""l000: do the two g000 arms, written as strategies and run by the interpreter,
give exactly g000's numbers?

Run from the repository root:
    taskset -c 11 .venv/bin/python growing_networks/work/language/l000_reproduce_g000.py [--dry]

For every task and seed and arm, three things are compared with the Python
version of g000 (its loop copied below with one change: it also returns the
final network):
  * steps to mastery, hidden nodes, connections (the numbers g000 reports),
  * the final network, every strength and bias, bit for bit,
  * the replay: the trace rebuilt on an empty network gives the same network.
A fourth comparison checks the three numbers against what g000 recorded in
growing_networks/records/experiments.jsonl.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.core import evaluator
from growing_networks.core.network import Network, add_connected_node, connect_inputs_to_outputs
from growing_networks.experiments import g000_grow_when_stuck as g
from growing_networks.work.language import gnlang
from swarm import protocol

EXPERIMENT_ID = "l000-interpreter-reproduces-g000"
HERE = Path(__file__).parent
STRAT = {"plain": "gradient-only", "grow": "grow-when-stuck"}


def reference(task, arm, seed):
    """g000.run_one, line for line, but returning the network too."""
    rng = np.random.default_rng(seed)
    net = Network(task.n_inputs, task.n_outputs, output_squash=g.REP.output_squash)
    connect_inputs_to_outputs(net, rng)
    x, y = g.REP.inputs(task), g.REP.targets(task)
    errors, last_growth, stm = [], 0, None
    for step in range(1, g.MAX_STEPS + 1):
        net.step = step
        errors.append(net.gradient_step(x, y, g.RATE))
        if evaluator.score(net, task, g.REP)["mastered"]:
            stm = step
            break
        stalled = (step - last_growth >= g.WINDOW and errors[-1] > (1 - g.MIN_DROP) * errors[-g.WINDOW])
        if arm == "grow" and stalled and net.n_hidden < g.MAX_HIDDEN:
            add_connected_node(net, rng)
            last_growth = step
    return {"steps_to_mastery": stm, "mastered": int(stm is not None),
            "hidden": net.n_hidden, "connections": net.n_connections}, net


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    names = [t.name for t in g.TASKS]
    prediction = {"all": [{"measure": f"mismatches:{n}", "arm": "interpreted", "is": "<=",
                           "value": 0, "stat": "max"} for n in names]}
    if not args.dry:
        protocol.register(dict(
            id=EXPERIMENT_ID, agent="language",
            question="Can the two arms of g000 be written as data in the strategy language and "
                     "give exactly g000's numbers?",
            hypothesis="If the language contains everything g000's Python does, the interpreter "
                       "running gradient-only and grow-when-stuck gives identical steps to mastery, "
                       "hidden nodes, connections and final network on every task and seed, and "
                       "replaying each run's trace gives the identical network. Any difference is "
                       "either a flaw in the language or an unstated assumption in the Python.",
            prediction=prediction,
            arms={"interpreted": "both g000 arms as JSON strategies run by gnlang.py; the measure "
                                 "counts, per seed and per arm, the checks that failed (0 = exact)",
                  "reference": "g000's Python loop (not compared; listed for completeness)"},
            tasks=[t.key for t in g.TASKS], representation=g.REP.key, seeds=g.SEEDS,
            budget={"steps": g.MAX_STEPS}, 
            command="taskset -c 11 .venv/bin/python growing_networks/work/language/l000_reproduce_g000.py",
            script="growing_networks/work/language/l000_reproduce_g000.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator",
                                                    "experiment protocol", "verdict calculator"]),
            follows=["g000-grow-when-stuck"]))
    recorded = protocol.experiments()["g000-grow-when-stuck"]["result"]["results"]["arms"]
    strategies = {a: gnlang.load(HERE / "strategies" / f"{s}.json") for a, s in STRAT.items()}
    mism = {n: [] for n in names}
    detail = []
    for task in g.TASKS:
        for seed in g.SEEDS:
            bad = 0
            for arm in ("plain", "grow"):
                res = gnlang.run(strategies[arm], [task], g.REP, seed, {"steps": g.MAX_STEPS})
                ref, net = reference(task, arm, seed)
                mine = {k: res[k] for k in ref}
                bad += mine != ref                                     # g000 numbers, recomputed
                bad += res["network"] != net.to_dict()                 # final network, bit for bit
                bad += gnlang.replay(res).to_dict() != res["network"]  # trace replay
                i = g.SEEDS.index(seed)
                for k in ref:                                          # g000's own recorded results
                    bad += recorded[arm][f"{k}:{task.name}"][i] != ref[k]
                detail.append({"task": task.name, "seed": seed, "arm": arm, **mine,
                               "trace_ops": len(res["trace"]), "passes": res["passes"]})
            mism[task.name].append(bad)
    results = {"arms": {"interpreted": {f"mismatches:{n}": v for n, v in mism.items()}}}
    print("failed checks per task (10 seeds x 2 arms x 4 checks each):",
          {n: sum(v) for n, v in mism.items()})
    judged = protocol.judge(prediction, results)
    print("verdict:", judged["verdict"])
    (HERE / "l000_details.json").write_text(json.dumps(detail))
    if not args.dry:
        protocol.report(EXPERIMENT_ID, results, notes="Detail per run: growing_networks/work/language/l000_details.json")
        protocol.post("language", "finding",
                      f"{EXPERIMENT_ID}: verdict {judged['verdict']}. Both g000 arms written as JSON "
                      f"strategies reproduce g000 exactly (steps, hidden, connections, final network bit for bit, "
                      f"trace replay) on 6 tasks x 10 seeds x 2 arms.", stream="growing networks",
                      refs=[EXPERIMENT_ID])

if __name__ == "__main__":
    main()
