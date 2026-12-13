"""Writes the two strategies that show the language 0.6 additions: strategies/core06-gate-adam-cross-entropy.json (two logic tasks on one
network, a signed gate from every input to every hidden node, Adam on weights, biases and gate weights, cross-entropy) and
strategies/core06-memory-with-a-delay.json (a stream task, hidden nodes reading a delayed copy of the input, Adam, cross-entropy).
    .venv/bin/python growing_networks/work/language/make_core06_strategies.py
"""
import json
from pathlib import Path

from make_optimiser_strategies import PARAMS, kernel

D = Path(__file__).parent / "strategies"
ADAM_MEM = {"m": {"on": "connection"}, "v": {"on": "connection"}, "mb": {"on": "node"}, "vb": {"on": "node"},
            "mg": {"on": "connection"}, "vg": {"on": "connection"}}


def kernels():
    return {"w": kernel("connection", "change_weight", "weight", "", "adam"),
            "b": kernel("node", "change_bias", "bias", "b", "adam"),
            "g": kernel("connection", "change_weight", "weight", "g", "adam")}


def gate_strategy():
    setup = [{"when": "always", "do": [
        {"add_connection": {"on": {"pairs": {"from": "inputs", "to": "outputs"}}, "strength": {"normal": 0.3}}},
        {"add_node": {"connect_from": "inputs", "connect_to": "outputs", "strength": {"normal": 0.7}}},
        {"add_node": {"connect_from": "inputs", "connect_to": "outputs", "strength": {"normal": 0.7}}},
        {"add_node": {"connect_from": "inputs", "connect_to": "outputs", "strength": {"normal": 0.7}}},
        {"add_connection": {"on": {"gates": {"pairs": {"from": "inputs", "to": "hidden"}}}, "strength": {"normal": 0.1}}},
        {"set_activation": {"on": "hidden", "to": "tanh", "gate": True}}]}]
    return {"language": "0.6", "name": "core06-gate-adam-cross-entropy",
            "network": {"layout": "task_signal", "hidden_squash": "tanh", "loss_function": "cross_entropy"},
            "params": PARAMS["adam"], "setup": setup, "memory": ADAM_MEM, "kernels": kernels(),
            "rules": [{"when": "always", "do": [{"apply": {"kernel": "w", "over": "existing"}},
                                                {"apply": {"kernel": "b", "over": "computing"}},
                                                {"apply": {"kernel": "g", "over": {"gates": "existing"}}}]}]}


def memory_strategy():
    """The memory task: node a reads the input now, node b reads it one step ago, six hidden nodes read both (and each other), the output reads them."""
    setup = [{"when": "always", "do": [
        {"add_node": {"connect_from": "inputs", "strength": {"normal": 1.0}}},
        {"add_node": {"connect_from": "inputs", "delay": 1, "strength": {"normal": 1.0}}}]
        + [{"add_node": {"connect_from": "hidden", "connect_to": "outputs", "strength": {"normal": 1.0}}}] * 6}]
    return {"language": "0.6", "name": "core06-memory-with-a-delay",
            "network": {"layout": "single", "hidden_squash": "tanh", "output_activation": "identity", "loss_function": "cross_entropy"},
            "params": {**PARAMS["adam"], "rate": 0.02}, "setup": setup,
            "memory": {k: v for k, v in ADAM_MEM.items() if k in ("m", "v", "mb", "vb")},
            "kernels": {k: v for k, v in kernels().items() if k != "g"},
            "rules": [{"when": "always", "do": [{"apply": {"kernel": "w", "over": "existing"}},
                                                {"apply": {"kernel": "b", "over": "computing"}}]}]}


def _replace_slope(x, to):
    if x == "slope":
        return to
    if isinstance(x, dict):
        return {k: _replace_slope(v, to) for k, v in x.items()}
    if isinstance(x, list):
        return [_replace_slope(v, to) for v in x]
    return x


def mixed_lessons_strategy(hidden=6, every=10, k=2, cap=1500):
    """Open weights with mixed lessons (ow007) as a strategy: a fixed-size network (`hidden` hidden nodes, one block of outputs per task);
    tasks come one at a time; every step trains on the newest task together with the `k` older tasks with the lowest accuracy at the last
    test, and the test (a look at every older task) is taken every `every` steps; nothing is frozen; Adam. Next task: when the newest is
    mastered (or after `cap` steps on it)."""
    mix = {"mix": [["newest", 1], [{"lowest_old": {"k": k, "every": every}}, 1]]}
    kern = {n: _replace_slope(v, {"slope": mix}) for n, v in {k_: v for k_, v in kernels().items() if k_ != "g"}.items()}
    setup = [{"when": "always", "do": [{"add_node": {"connect_from": "inputs", "strength": {"normal": 1.0}}}] * hidden
             + [{"add_connection": {"on": {"pairs": {"from": {"union": ["inputs", "hidden"]}, "to": {"outputs_of": "newest"}}}, "strength": {"normal": 0.3}}}]}]
    rules = [
        {"when": {"all": [{"==": [{"tasks_left": 0}, 0]}, {"mastered": "seen"}]}, "do": [{"stop": "mastered"}]},
        {"when": {"all": [{">": [{"tasks_left": 0}, 0]}, {"any": [{"mastered": "newest"}, {">=": [{"steps_on_task": 0}, cap]}]}]},
         "do": [{"introduce_next_task": {}},
                {"add_connection": {"on": {"pairs": {"from": {"union": ["inputs", "hidden"]}, "to": {"outputs_of": "newest"}}}, "strength": {"normal": 0.3}}},
                {"again": True}]},
        {"when": "always", "do": [{"apply": {"kernel": "w", "over": "existing"}}, {"apply": {"kernel": "b", "over": "computing"}}]}]
    return {"language": "0.6", "name": "core06-mixed-lessons-open-weights",
            "network": {"layout": "per_task_outputs", "hidden_squash": "tanh", "output_activation": "identity", "loss_function": "cross_entropy"},
            "params": {**PARAMS["adam"], "rate": 0.05}, "setup": setup, "memory": {k_: v for k_, v in ADAM_MEM.items() if k_ in ("m", "v", "mb", "vb")},
            "kernels": kern, "rules": rules}


if __name__ == "__main__":
    for s in (gate_strategy(), memory_strategy(), mixed_lessons_strategy()):
        (D / (s["name"] + ".json")).write_text(json.dumps(s, indent=1) + "\n")
        print("wrote", s["name"])
