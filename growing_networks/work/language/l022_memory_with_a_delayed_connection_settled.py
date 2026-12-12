"""l022: the first task that needs memory ('is this input the same as the one before?') is learned by a network with one delayed
connection and not by the same network without it. 16 streams of 4 inputs (the complete task), cross-entropy loss, Adam 1500 steps, 6 hidden nodes in the middle layer, start scale 1.0.
    taskset -c 12 .venv/bin/python growing_networks/work/language/l022_memory_with_a_delayed_connection.py register|run|report
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.work.language import extnet as X
from swarm import protocol

HERE = Path(__file__).parent
EID = "l022-memory-with-a-delayed-connection"
OUT = HERE / "l022_runs.jsonl"
SEEDS = list(range(400, 410))
PRED = {"all": [{"measure": "learned", "arm": "with_delay", "is": ">=", "value": 0.8, "stat": "mean"},
                {"measure": "step_accuracy", "arm": "without_delay", "is": "<=", "value": 0.5 + 1e-9, "stat": "max"}]}

if __name__ == "__main__":
    c = sys.argv[1]
    if c == "register":
        protocol.register(dict(
            id=EID, agent="language",
            question="Does one delayed connection give a network the memory needed to say whether the input is the same as the one before it?",
            hypothesis="With a delay of one step on one connection (input to node b) the network answers every step of all 16 streams correctly in at least 8 of 10 runs; "
                       "the identical network with that delay set to 0 cannot beat chance: on the complete task a network that sees only the present input is right on exactly half of the answered steps at best.",
            prediction=PRED, arms={"with_delay": "extnet.memory_network(delayed=True): input->b has delay 1", "without_delay": "the same, delay 0 (control)"},
            tasks=["same_as_last: all 16 streams of 4 inputs (+1/-1); answers at steps 2 to 4"], representation="+1/-1 inputs and targets; output read by its sign",
            seeds=SEEDS, budget={"steps": 1500, "optimiser": "Adam 0.02", "loss": "cross_entropy"},
            command="OMP_NUM_THREADS=1 taskset -c 12 .venv/bin/python growing_networks/work/language/l022_memory_with_a_delayed_connection.py run",
            script="growing_networks/work/language/l022_memory_with_a_delayed_connection.py",
            components=protocol.component_versions(["network", "experiment protocol", "verdict calculator"]),
            follows=["l021-memory-with-a-delayed-connection"],
            notes="l021 (3 nodes in the middle layer, start scale 0.5, 2000 steps, seeds 200 to 209) was refuted: 4 of 10 learned. These settings (6 middle nodes, scale 1.0) were chosen on seeds 300 to 307 (probe_memory.log: 8 of 8 learned), so seeds 400 to 409 are fresh. Uses extnet.py (an extension of the core network, own folder). 'learned' is 1 when every answered step of every stream is right (accuracy 1 on the task)."))
    elif c == "run":
        xs, ys, mask = X.same_as_last()
        with open(OUT, "w") as f:
            for arm, delayed in (("with_delay", True), ("without_delay", False)):
                for s in SEEDS:
                    net = X.memory_network(np.random.default_rng(s), delayed, hidden=6, scale=1.0)
                    X.adam_train(net, xs, ys, mask, 1500)
                    acc = net.accuracy(xs, ys, mask)
                    f.write(json.dumps(dict(arm=arm, seed=s, learned=int(acc == 1.0), accuracy=acc, step_accuracy=net.step_accuracy(xs, ys, mask))) + "\n")
    elif c == "report":
        rows = [json.loads(l) for l in OUT.read_text().splitlines()]
        res = {"arms": {a: {k: [r[k] for r in rows if r["arm"] == a] for k in ("learned", "accuracy", "step_accuracy")} for a in ("with_delay", "without_delay")}}
        print(protocol.report(EID, res, agent="language")["verdict"])
        for a in res["arms"]:
            print(a, sum(res["arms"][a]["learned"]), "of 10 learned; max step accuracy", max(res["arms"][a]["step_accuracy"]))
