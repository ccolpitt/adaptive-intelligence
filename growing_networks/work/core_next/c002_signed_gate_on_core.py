"""c002: eight logic tasks on ONE answer neuron with four hidden neurons, on the shared network 0.3: a signed gate (tanh multiplier) learns
all eight on every run, a gate from 0 to 1 does not. Reproduces s001 (round four, shared-io's private torch code).
The network: 3 question inputs (+1/-1, 0 where the task has fewer inputs) and 8 task inputs (one-hot, the task's name); 4 hidden neurons
(tanh), each reading the 3 question inputs; ONE output neuron (identity, a logit, bias frozen at 0) reading the 4 hidden neurons.
Arms: gate_signed (a gate connection from every task input to every hidden neuron, multiplier tanh), gate_unsigned (same, sigmoid),
inputs (the control: the task inputs are ordinary additive connections). Cross-entropy, Adam (rate 0.1, full batch, at most 1000 steps),
stop when every task is right with the gates hardened (the multiplier is exactly -1/0/+1 or 0/1, so a switched-off neuron is truly off).
    OMP_NUM_THREADS=1 PYTHONPATH=. taskset -c 12 .venv/bin/python growing_networks/work/core_next/c002_signed_gate_on_core.py register|run|report
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "growing_networks" / "work" / "shared_io"))
from growing_networks.core.network import Network
import torchref
import sio                                           # only for the eight task tables and their questions
from swarm import protocol

HERE = Path(__file__).parent
EID = "c002b-signed-gate-on-the-shared-network"
OUT = HERE / "c002_runs.jsonl"
SEEDS = list(range(300, 310))
ARMS = ["gate_signed", "gate_unsigned", "inputs"]
H, MAX_STEPS, LR = 4, 1000, 0.1
PRED = {"all": [{"measure": "all_learned", "arm": "gate_signed", "is": ">=", "value": 1, "stat": "min"},
                {"measure": "all_learned", "arm": "gate_unsigned", "is": "<=", "value": 0.1, "stat": "mean"}]}


def data():
    tasks = sio.TASKS8
    X, Y, T = [], [], []
    for k, t in enumerate(tasks):
        x, y = sio.questions(t)
        x = x[:, :3]
        reps = 8 // len(y)                              # every task gets 8 rows, so the mean over rows is the mean over tasks
        for _ in range(reps):
            X.append(x); Y.append(y); T.append(np.full(len(y), k))
    X, Y, T = np.concatenate(X), np.concatenate(Y), np.concatenate(T)
    inst = np.eye(len(tasks))[T]
    return np.concatenate([X, inst], 1), np.where(Y > 0, 1.0, -1.0), T


def build(arm, seed):
    r = np.random.default_rng(seed)
    net = Network(3 + 8, 1, "tanh", "identity")
    hs = [net.add_node() for _ in range(H)]
    ins, o = net.input_ids, net.output_ids[0]
    for h in hs:
        for i in ins[:3]:
            net.add_connection(i, h, float(r.normal(0, 1 / np.sqrt(3))))
        net.add_connection(h, o, float(r.normal(0, 1 / np.sqrt(H))))
        for i in ins[3:]:
            if arm == "inputs":
                net.add_connection(i, h, float(r.normal(0, 1 / np.sqrt(3))))
            else:
                net.add_connection(i, h, float(r.normal(0, 0.1)), kind="gate")
        if arm != "inputs":
            net.set_activation(h, "tanh" if arm == "gate_signed" else "sigmoid", gate=True)
    net.change_plasticity(-1.0, node=o)                 # no output bias: the shared output has no state of its own
    return net


def hard_accuracy(net, X, Y, T):
    h = net.copy()
    h.gate_name = [None if g is None else ("hard_signed" if g == "tanh" else "hard_unsigned") for g in h.gate_name]
    out = h.run(X)[:, 0]
    ok = (np.sign(out) == Y)
    return np.array([ok[T == k].mean() for k in range(8)])


def run_one(arm, seed):
    X, Y, T = data()
    net = build(arm, seed)
    state, p = {}, {"rate": LR, "b1": 0.9, "b2": 0.999, "eps": 1e-8}
    steps = 0
    for t in range(1, MAX_STEPS + 1):
        acc = hard_accuracy(net, X, Y, T)
        if (acc == 1).all():
            break
        _, gw, gb, gg = net.loss_and_gradients(X[None], Y[None, :, None], np.ones((1, len(Y)), bool), "cross_entropy")
        d = torchref.numpy_step("adam", state, {"w": gw * net.exists, "b": gb * (np.array(net.kind) != "in"), "g": gg}, p,
                                {"w": net.weight, "b": net.bias, "g": net.gate_weight}, None, t)
        net.change_all(d["w"], d["b"], d["g"] if net.n_gates else None)
        steps = t
    acc = hard_accuracy(net, X, Y, T)
    return dict(arm=arm, seed=seed, steps=steps, tasks_learned=int((acc == 1).sum()), all_learned=int((acc == 1).all()))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "register":
        protocol.register(dict(
            id=EID, agent="core",
            question="On the shared network 0.3, does a signed gate let one shared answer neuron with four hidden neurons learn all eight logic tasks, and does a gate from 0 to 1 fail?",
            hypothesis="Reproducing s001: the signed gate (tanh multiplier, built from the network's own gate connections) learns all eight tasks on 10 of 10 runs; the gate from 0 to 1 (sigmoid multiplier) learns all eight on at most 1 of 10 runs (s001 measured 0 of 10; it reached 5 or 6 of the 8 tasks).",
            prediction=PRED,
            arms={"gate_signed": "gate connections from each task input to each hidden neuron, multiplier tanh (-1..+1)",
                  "gate_unsigned": "the same with a sigmoid multiplier (0..1)",
                  "inputs": "control: the task inputs are additive connections into the hidden neurons (s001: 4 of 10)"},
            tasks=[t.name for t in sio.TASKS8], representation="logic bits +1/-1 (0 = absent), task as a one-hot instruction, one logit answered by its sign",
            seeds=SEEDS, budget={"max_steps": MAX_STEPS, "rate": LR, "optimiser": "Adam, full batch, cross-entropy", "hidden": H},
            command="OMP_NUM_THREADS=1 PYTHONPATH=. taskset -c 12 .venv/bin/python growing_networks/work/core_next/c002_signed_gate_on_core.py run",
            script="growing_networks/work/core_next/c002_signed_gate_on_core.py",
            components=protocol.component_versions(["network", "experiment protocol", "verdict calculator"]),
            follows=["s001-name-the-task", "c002-signed-gate-on-the-shared-network"],
            notes="Re-registration: c002-signed-gate-on-the-shared-network used the statistic sum, which the verdict calculator does not have, so it could not be reported; this record has the same hypothesis with mean (at most 0.1 means at most 1 of 10). The run had not been reported on when this was written. s001 numbers at 8 tasks and 4 hidden neurons: gates 10 of 10 (median 37 steps), gate 0 of 10, inputs 4 of 10. This run uses the shared network's own gate operation instead of private torch code; initial numbers are drawn with numpy, so the seeds are fresh (300-309). Hardened gates: the signed multiplier becomes -1, 0 or +1, the unsigned one 0 or 1."))
    elif c == "run":
        with open(OUT, "w") as f:
            for arm in ARMS:
                for s in SEEDS:
                    f.write(json.dumps(run_one(arm, s)) + "\n")
                    f.flush()
    elif c == "report":
        rows = [json.loads(l) for l in OUT.read_text().splitlines()]
        res = {"arms": {a: {k: [r[k] for r in rows if r["arm"] == a] for k in ("all_learned", "tasks_learned", "steps")} for a in ARMS}}
        print(protocol.report(EID, res, agent="core", notes="ten runs per arm")["verdict"])
        for a in ARMS:
            v = res["arms"][a]
            print(a, sum(v["all_learned"]), "of 10 learned all eight; tasks learned", v["tasks_learned"], "median steps", sorted(v["steps"])[5])
