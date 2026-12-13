"""c001: the six optimisers, written as rules over the SHARED network's own gradients, agree with torch.optim (float64) after 100 steps.
Reproduces l020 (round four, run through the interpreter on the old network) directly on the shared network 0.3, and extends it to the
new parts: cross-entropy, a per-node activation function, gates, delays and hidden nodes reading hidden nodes.
    OMP_NUM_THREADS=1 PYTHONPATH=. taskset -c 12 .venv/bin/python growing_networks/work/core_next/c001_optimisers_vs_torch_on_core.py register|run|report
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from growing_networks.core import representations as R, tasks
from growing_networks.core.network import Network, add_connected_node, connect_inputs_to_outputs
import torchref
from swarm import protocol

HERE = Path(__file__).parent
EID = "c001-optimisers-vs-torch-on-the-shared-network"
OUT = HERE / "c001_runs.jsonl"
OPTS = ["gradient_descent", "momentum", "rmsprop", "adam", "adamw", "sign_descent"]
PLAIN_TASKS = [tasks.SAME, tasks.AND_THEN_OR]
SEEDS = list(range(100, 105))
RICH_SEEDS = list(range(200, 210))
PRED = {"all": [{"measure": "max_diff", "arm": f"{o}/{fam}", "is": "<", "value": 1e-9, "stat": "max"}
                for o in OPTS for fam in ("plain", "rich")]}


def plain_net(task, seed):
    rng = np.random.default_rng(seed)
    net = Network(task.n_inputs, task.n_outputs, output_squash=R.SIGNED.output_squash)
    connect_inputs_to_outputs(net, rng, 0.3)
    for _ in range(3):
        add_connected_node(net, rng, 0.7)
    x, y = R.SIGNED.inputs(task), R.SIGNED.targets(task)
    return net, x[None], y[None], np.ones((1, len(x)), bool), "squared"


def rich_net(seed):
    """Per-node activations (tanh, relu, sigmoid, identity), hidden nodes reading hidden nodes, three gates (two functions),
    three delayed connections (one a loop on a hidden node, one from an output back into a hidden node), cross-entropy on a stream task."""
    r = np.random.default_rng(seed)
    net = Network(3, 2, "tanh", "identity")
    hs = [net.add_node(bias=float(r.normal(0, .3)), activation=("tanh", "relu", "sigmoid", "identity")[k % 4]) for k in range(6)]
    for h in hs:
        for i in net.input_ids:
            net.add_connection(i, h, float(r.normal(0, 1)))
    for k, h in enumerate(hs):
        for h2 in hs[k + 1:]:
            if r.random() < .5:
                net.add_connection(h, h2, float(r.normal(0, 1)))
    for h in hs:
        for o in net.output_ids:
            net.add_connection(h, o, float(r.normal(0, 1)))
    for k in (0, 2, 4):
        net.add_connection(net.input_ids[k % 3], hs[k], float(r.normal(0, 1)), kind="gate")
        net.set_activation(hs[k], ("tanh", "sigmoid")[(k // 2) % 2], gate=True)
    net.add_connection(hs[0], hs[0], 0.4, delay=1)
    net.add_connection(net.output_ids[0], hs[2], 0.3, delay=2)
    net.add_connection(hs[3], hs[1], -0.5, delay=1)
    xs = r.normal(size=(5, 6, 3))
    ys = np.where(r.random((5, 6, 2)) > .5, 1.0, -1.0)
    return net, xs, ys, r.random((5, 6)) > .3, "cross_entropy"


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "register":
        protocol.register(dict(
            id=EID, agent="core",
            question="Do the six optimisers, written as rules over the shared network's own gradients, give the same weights as torch.optim, including with cross-entropy, per-node activations, gates, delays and hidden nodes reading hidden nodes?",
            hypothesis="After 100 steps from identical starting numbers the largest difference over every weight, bias and gate weight is below 1e-9 for every optimiser in both families (round four's l020 measured at most 9.1e-15 through the interpreter on the old network; rounding is about 1e-15).",
            prediction=PRED,
            arms={f"{o}/{fam}": f"{o}: numpy rule over net.loss_and_gradients applied with net.change_all, against torch.optim on an independent float64 torch forward pass ({'sign descent has no torch.optim version: hand-written torch.sign step' if o == 'sign_descent' else o}); family {fam}"
                  for o in OPTS for fam in ("plain", "rich")},
            tasks=["plain: same, and_then_or (3 hidden nodes, squared loss, signed codes; as l020)", "rich: random stream task, 5 steps x 6 questions, cross-entropy, 6 hidden nodes with mixed activations, 3 gates, 3 delays"],
            representation="signed (+1/-1) codes", seeds=SEEDS + RICH_SEEDS, budget={"steps": 100},
            command="OMP_NUM_THREADS=1 PYTHONPATH=. taskset -c 12 .venv/bin/python growing_networks/work/core_next/c001_optimisers_vs_torch_on_core.py run",
            script="growing_networks/work/core_next/c001_optimisers_vs_torch_on_core.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "experiment protocol", "verdict calculator"]),
            follows=["l020-optimisers-vs-torch"],
            notes="plain family: 10 runs per optimiser (2 tasks x seeds 100-104); rich family: 10 runs per optimiser (seeds 200-209). components.json still lists network 0.2 until the coordinator bumps it; the code run is core/network.py 0.3."))
    elif c == "run":
        with open(OUT, "w") as f:
            for o in OPTS:
                for t in PLAIN_TASKS:
                    for s in SEEDS:
                        r = torchref.compare(*plain_net(t, s)[:1], o, *plain_net(t, s)[1:])
                        f.write(json.dumps(dict(arm=f"{o}/plain", task=t.name, seed=s, **r)) + "\n")
                for s in RICH_SEEDS:
                    net, xs, ys, mask, loss = rich_net(s)
                    r = torchref.compare(net, o, xs, ys, mask, loss)
                    f.write(json.dumps(dict(arm=f"{o}/rich", task="stream", seed=s, **r)) + "\n")
    elif c == "report":
        rows = [json.loads(l) for l in OUT.read_text().splitlines()]
        arms = sorted({r["arm"] for r in rows})
        res = {"arms": {a: {"max_diff": [r["max_diff"] for r in rows if r["arm"] == a], "moved": [r["moved"] for r in rows if r["arm"] == a]} for a in arms}}
        print(protocol.report(EID, res, agent="core", notes="ten runs per optimiser and family")["verdict"])
        for a in arms:
            print(a, f"max diff {max(res['arms'][a]['max_diff']):.2e}", f"min moved {min(res['arms'][a]['moved']):.3f}")
