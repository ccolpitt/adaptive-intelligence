"""c003: one delayed connection on the shared network 0.3 learns 'is this input the same as the one before?' (reproduces l022).
All 16 streams of 4 inputs (+1/-1); the answer at steps 2 to 4 is +1 if the input equals the one before, else -1. Network: input x; node a reads x now;
node b reads x one step ago (the one delayed connection; delay 0 in the control); six hidden nodes read a and b; the output (identity, a logit) reads them.
Cross-entropy, Adam rate 0.02, 1500 steps, start scale 1.0, ten fresh seeds (500-509).
    OMP_NUM_THREADS=1 PYTHONPATH=. taskset -c 12 .venv/bin/python growing_networks/work/core_next/c003_delay_memory_on_core.py register|run|report
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from growing_networks.core.network import Network
import torchref
from swarm import protocol

HERE = Path(__file__).parent
EID = "c003-delay-memory-on-the-shared-network"
OUT = HERE / "c003_runs.jsonl"
SEEDS = list(range(500, 510))
PRED = {"all": [{"measure": "learned", "arm": "with_delay", "is": ">=", "value": 0.8, "stat": "mean"},
                {"measure": "step_accuracy", "arm": "without_delay", "is": "<=", "value": 0.5 + 1e-9, "stat": "max"}]}


def same_as_last(length=4):
    streams = np.array([[1.0 if (s >> k) & 1 else -1.0 for k in range(length)] for s in range(2 ** length)])
    xs = streams.T[:, :, None]
    ys = np.zeros_like(xs)
    ys[1:] = np.where(xs[1:] == xs[:-1], 1.0, -1.0)
    mask = np.ones(xs.shape[:2], bool)
    mask[0] = False
    return xs, ys, mask


def memory_net(rng, delayed, hidden=6, scale=1.0):
    net = Network(1, 1, "tanh", "identity")
    x, o = net.input_ids[0], net.output_ids[0]
    a, b = net.add_node(), net.add_node()
    cs = [net.add_node() for _ in range(hidden)]
    net.add_connection(x, a, float(rng.normal(0, scale)))
    net.add_connection(x, b, float(rng.normal(0, scale)), delay=1 if delayed else 0)
    for c in cs:
        net.add_connection(a, c, float(rng.normal(0, scale)))
        net.add_connection(b, c, float(rng.normal(0, scale)))
        net.add_connection(c, o, float(rng.normal(0, scale)))
    return net


def train_and_score(delayed, seed, steps=1500):
    xs, ys, mask = same_as_last()
    net = memory_net(np.random.default_rng(seed), delayed)
    state, p = {}, {"rate": 0.02, "b1": 0.9, "b2": 0.999, "eps": 1e-8}
    for t in range(1, steps + 1):
        _, gw, gb, gg = net.loss_and_gradients(xs, ys, mask, "cross_entropy")
        d = torchref.numpy_step("adam", state, {"w": gw * net.exists, "b": gb * (np.array(net.kind) != "in")}, p,
                                {"w": net.weight, "b": net.bias}, None, t)
        net.change_all(d["w"], d["b"])
    out = net.run_stream(xs)
    right = (np.sign(out) == np.sign(ys))[:, :, 0]
    return dict(learned=int((right | ~mask).all()), step_accuracy=float(right[mask].mean()))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "register":
        protocol.register(dict(
            id=EID, agent="core",
            question="On the shared network 0.3, does one delayed connection give the network the memory to say whether the input is the same as the one before it?",
            hypothesis="Reproducing l022: with delay 1 on the one connection input to node b, the network answers every step of all 16 streams correctly on at least 8 of 10 runs (l022: 10 of 10); with the delay set to 0 it cannot beat half of the answered steps (l022: none above 0.5), because a network that sees only the present input is right on exactly half of the answers at best.",
            prediction=PRED, arms={"with_delay": "input -> b has delay 1", "without_delay": "control: the same, delay 0"},
            tasks=["same_as_last: all 16 streams of 4 inputs; answers at steps 2 to 4"], representation="+1/-1 inputs and targets; output read by its sign",
            seeds=SEEDS, budget={"steps": 1500, "optimiser": "Adam 0.02", "loss": "cross_entropy", "hidden": 6, "start_scale": 1.0},
            command="OMP_NUM_THREADS=1 PYTHONPATH=. taskset -c 12 .venv/bin/python growing_networks/work/core_next/c003_delay_memory_on_core.py run",
            script="growing_networks/work/core_next/c003_delay_memory_on_core.py",
            components=protocol.component_versions(["network", "experiment protocol", "verdict calculator"]),
            follows=["l022-memory-with-a-delayed-connection"],
            notes="Uses the shared network's own delay and run_stream (l022 used the extension network in the language folder). Same settings as l022 (6 hidden nodes, scale 1.0), new seeds 500-509. 'learned' = every answered step of every stream right."))
    elif c == "run":
        with open(OUT, "w") as f:
            for arm, dl in (("with_delay", True), ("without_delay", False)):
                for s in SEEDS:
                    f.write(json.dumps(dict(arm=arm, seed=s, **train_and_score(dl, s))) + "\n")
                    f.flush()
    elif c == "report":
        rows = [json.loads(l) for l in OUT.read_text().splitlines()]
        res = {"arms": {a: {k: [r[k] for r in rows if r["arm"] == a] for k in ("learned", "step_accuracy")} for a in ("with_delay", "without_delay")}}
        print(protocol.report(EID, res, agent="core", notes="ten runs per arm")["verdict"])
        for a in res["arms"]:
            print(a, sum(res["arms"][a]["learned"]), "of 10 learned; step accuracy range", min(res["arms"][a]["step_accuracy"]), max(res["arms"][a]["step_accuracy"]))
