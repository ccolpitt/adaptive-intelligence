"""Writes three strategies that use addresses and regions (design 0.5, section 5.1) to strategies/region-*.json.
    .venv/bin/python growing_networks/work/language/make_region_strategies.py
"""
import json
from pathlib import Path
D = Path(__file__).parent / "strategies"

GD = [{"change_weight": {"on": "existing", "by": {"times": [-0.5, "slope"]}}},
      {"change_bias": {"on": "computing", "by": {"times": [-0.5, "slope"]}}}]

# 1. Freeze the input cone of the output of the task just learned. Everything that feeds that output (the output, the hidden nodes
#    that reach it, the inputs) stops changing: the plasticity of every connection into a cone node, and of the cone nodes' biases,
#    goes to 0. The next task can still use those nodes, but cannot change them.
CONE = {"input_cone": {"outputs_of": "current"}, "inclusive": True}
freeze = {
    "language": "0.5", "name": "freeze-the-input-cone-of-the-learned-output",
    "network": {"layout": "per_task_outputs", "hidden_squash": "tanh"},
    "setup": [{"when": "always", "do": [{"add_connection": {"on": {"pairs": {"from": "inputs", "to": {"outputs_of": "current"}}}, "strength": {"normal": 0.5}}}]}],
    "rules": [
        {"when": {"all": [{"stalled": {"window": 50, "drop": 0.01}}, {"not": {"mastered": "current"}}, {"<": [{"size": "hidden"}, 3]}]},
         "do": [{"add_node": {"connect_from": "inputs", "connect_to": {"outputs_of": "seen"}, "strength": {"normal": 1.0}}}]},
        {"when": {"not": {"shape_changed": "this_step"}}, "do": GD},
        {"when": {"mastered": "current"},
         "do": [{"change_plasticity": {"on": {"pairs": {"from": "all", "to": CONE}, "which": "existing"}, "by": -1}},
                {"change_bias_plasticity": {"on": {"intersection": [CONE, "computing"]}, "by": -1}}]},
        {"when": {"all": [{"mastered": "current"}, {">": [{"tasks_left": None}, 0]}]},
         "do": [{"introduce_next_task": {}},
                {"add_connection": {"on": {"pairs": {"from": "inputs", "to": {"outputs_of": "newest"}}}, "strength": {"normal": 0.5}}}]},
        {"when": {"all": [{"==": [{"tasks_left": None}, 0]}, {"mastered": "seen"}]}, "do": [{"stop": "mastered"}]}]}

# 2. Add one node that reads the five nodes (inputs or hidden) with the largest attribution for the current task. One step only.
top5 = {
    "language": "0.5", "name": "add-a-node-reading-the-five-nodes-with-the-largest-attribution",
    "network": {"layout": "single", "hidden_squash": "tanh"},
    "setup": [{"when": "always", "do": [
        {"add_connection": {"on": {"pairs": {"from": "inputs", "to": "outputs"}}, "strength": {"normal": 0.3}}},
        {"add_node": {"connect_from": "inputs", "connect_to": "outputs", "strength": {"normal": 0.7}}},
        {"add_node": {"connect_from": "inputs", "connect_to": "outputs", "strength": {"normal": 0.7}}},
        {"add_node": {"connect_from": "inputs", "connect_to": "outputs", "strength": {"normal": 0.7}}}]}],
    "rules": [{"when": {"==": ["step", 1]},
               "do": [{"add_node": {"connect_from": {"of": {"union": ["inputs", "hidden"]}, "top": 5, "by": {"attribution": "current"}},
                                    "connect_to": "outputs", "strength": {"normal": 0.2}}}]}]}

# 3. Grow when stalled, with the new node reading the ball of radius 1 around the unlearned output, outputs left out. At first the
#    ball is the inputs; once there are hidden nodes it contains them too, so new hidden nodes read hidden nodes (a deeper network).
BALL = {"difference": [{"ball": {"of": {"outputs_of": "current"}, "k": 1}}, "outputs"]}
neighbourhood = {
    "language": "0.5", "name": "grow-a-node-that-reads-the-neighbourhood-of-the-output",
    "network": {"layout": "single", "hidden_squash": "tanh"},
    "setup": [{"when": "always", "do": [{"add_connection": {"on": {"pairs": {"from": "inputs", "to": "outputs"}}, "strength": {"normal": 0.1}}}]}],
    "rules": [
        {"when": {"all": [{"stalled": {"window": 50, "drop": 0.01}}, {"not": {"mastered": "current"}}, {"<": [{"size": "hidden"}, 4]}]},
         "do": [{"add_node": {"connect_from": BALL, "connect_to": "outputs", "strength": {"normal": 0.5}}}]},
        {"when": {"not": {"shape_changed": "this_step"}}, "do": GD},
        {"when": {"mastered": "current"}, "do": [{"stop": "mastered"}]}]}

for s in (freeze, top5, neighbourhood):
    (D / ("region-" + s["name"].replace(" ", "-") + ".json")).write_text(json.dumps(s, indent=1) + "\n")
    print("wrote", s["name"])
