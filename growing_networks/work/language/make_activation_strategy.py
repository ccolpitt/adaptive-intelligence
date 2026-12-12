"""Writes strategies/activation-grow-and-choose-relu.json: operation 11 in a strategy. The network is the extended one
("extended": true). When learning stalls a node is added, and the rule switches that node, and only that node, to ReLU.
    .venv/bin/python growing_networks/work/language/make_activation_strategy.py
"""
import json
from pathlib import Path

GD = [{"change_weight": {"on": "existing", "by": {"times": [-0.5, "slope"]}}},
      {"change_bias": {"on": "computing", "by": {"times": [-0.5, "slope"]}}}]
s = {"language": "0.5", "name": "grow-and-choose-relu",
     "network": {"layout": "single", "hidden_squash": "tanh", "extended": True},
     "setup": [{"when": "always", "do": [{"add_connection": {"on": {"pairs": {"from": "inputs", "to": "outputs"}}, "strength": {"normal": 0.1}}}]}],
     "rules": [
         {"when": {"all": [{"stalled": {"window": 50, "drop": 0.01}}, {"not": {"mastered": "current"}}, {"<": [{"size": "hidden"}, 3]}]},
          "do": [{"add_node": {"connect_from": "inputs", "connect_to": "outputs", "strength": {"normal": 0.7}}},
                 {"set_activation": {"on": "newest_hidden", "to": "relu"}}]},
         {"when": {"not": {"shape_changed": "this_step"}}, "do": GD},
         {"when": {"mastered": "current"}, "do": [{"stop": "mastered"}]}]}
out = Path(__file__).parent / "strategies" / "activation-grow-and-choose-relu.json"
out.write_text(json.dumps(s, indent=1) + "\n")
print("wrote", out.name)
