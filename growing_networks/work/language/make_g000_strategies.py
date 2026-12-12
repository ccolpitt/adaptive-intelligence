"""Writes the two arms of g000 as strategies (data) into strategies/."""
import json
from pathlib import Path

HERE = Path(__file__).parent
descent = {
    "when": "always",
    "do": [{"change_weight": {"on": "existing", "by": {"times": [-0.5, "slope"]}}},
           {"change_bias": {"on": "computing", "by": {"times": [-0.5, "slope"]}}}]}
stop = {"when": {"mastered": "current"}, "do": [{"stop": "mastered"}]}
setup = [{"when": "always",
          "do": [{"add_connection": {"on": {"pairs": {"from": "inputs", "to": "outputs"}},
                                     "strength": {"normal": 0.1}}}]}]
grow = {
    "when": {"all": [{"stalled": {"window": 200, "drop": 0.01}},
                     {"not": {"mastered": "current"}},
                     {"<": [{"size": "hidden"}, 6]}]},
    "do": [{"add_node": {"bias": 0.0, "connect_from": "inputs", "connect_to": "outputs",
                         "strength": {"normal": 0.1}}}]}
base = {"language": "0.2", "version": "0.1", "network": {"layout": "single", "hidden_squash": "tanh"},
        "setup": setup}
plain = {**base, "name": "gradient-only", "rules": [descent, stop]}
growing = {**base, "name": "grow-when-stuck", "rules": [descent, stop, grow]}
(HERE / "strategies" / "gradient-only.json").write_text(json.dumps(plain, indent=1) + "\n")
(HERE / "strategies" / "grow-when-stuck.json").write_text(json.dumps(growing, indent=1) + "\n")
