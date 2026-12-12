"""Writes the example local-rule strategies (design 0.4, section 5.6) to strategies/."""
import json
from pathlib import Path
D = Path(__file__).parent / "strategies"

def add_hidden(n, scale):
    return [{"when": "always", "do": [{"add_node": {"connect_from": "inputs", "connect_to": "outputs", "strength": {"normal": scale}}}] * n}]

SETUP2 = [{"when": "always", "do": [
    {"add_connection": {"on": {"pairs": {"from": "inputs", "to": "outputs"}}, "strength": {"normal": 0.1}}},
    {"add_node": {"connect_from": "inputs", "connect_to": "outputs", "strength": {"normal": 0.5}}},
    {"add_node": {"connect_from": "inputs", "connect_to": "outputs", "strength": {"normal": 0.5}}}]}]
STOP = {"when": {"mastered": "current"}, "do": [{"stop": "mastered"}]}

# 1. gradient descent's own update, as one local rule applied everywhere
gd = {"language": "0.4", "name": "gradient-descent-as-a-local-rule", "network": {"layout": "single", "hidden_squash": "tanh"},
      "params": {"rate": 0.5}, "setup": SETUP2,
      "kernels": {
          "gd_connection": {"item": "connection", "do": [{"change_weight": {"by": {"times": [{"neg": {"param": "rate"}}, "slope"]}}}]},
          "gd_node": {"item": "node", "do": [{"change_bias": {"by": {"times": [{"neg": {"param": "rate"}}, "slope"]}}}]}},
      "rules": [{"when": "always", "do": [{"apply": {"kernel": "gd_connection", "over": "existing"}},
                                          {"apply": {"kernel": "gd_node", "over": "computing"}}]}, STOP]}

# 2. the per-connection step rule from running averages (Adam), memory kept per connection and per bias
def adam_kernel(item, change, mems):
    m, v = mems
    corr = lambda b: {"plus": [1, {"neg": {"pow": [{"param": b}, "step"]}}]}
    return {"item": item, "do": [
        {"remember": {"name": m, "to": {"plus": [{"times": [{"param": "b1"}, {"memory": m}]}, {"times": [{"plus": [1, {"neg": {"param": "b1"}}]}, "slope"]}]}}},
        {"remember": {"name": v, "to": {"plus": [{"times": [{"param": "b2"}, {"memory": v}]}, {"times": [{"plus": [1, {"neg": {"param": "b2"}}]}, {"pow": ["slope", 2]}]}]}}},
        {change: {"by": {"neg": {"times": [{"param": "rate"}, {"div": [{"div": [{"memory": m}, corr("b1")]},
                                                                      {"plus": [{"sqrt": {"div": [{"memory": v}, corr("b2")]}}, {"param": "eps"}]}]}]}}}}]}

adam = {"language": "0.4", "name": "per-connection-step-from-running-averages", "network": {"layout": "single", "hidden_squash": "tanh"},
        "params": {"rate": 0.01, "b1": 0.9, "b2": 0.999, "eps": 1e-8}, "setup": SETUP2,
        "memory": {"m": {"on": "connection"}, "v": {"on": "connection"}, "mb": {"on": "node"}, "vb": {"on": "node"}},
        "kernels": {"adam_connection": adam_kernel("connection", "change_weight", ("m", "v")),
                    "adam_node": adam_kernel("node", "change_bias", ("mb", "vb"))},
        "rules": [{"when": "always", "do": [{"apply": {"kernel": "adam_connection", "over": "existing"}},
                                            {"apply": {"kernel": "adam_node", "over": "computing"}}]}, STOP]}

# 3. momentum only
mom_k = lambda item, change, m: {"item": item, "do": [
    {"remember": {"name": m, "to": {"plus": [{"times": [0.9, {"memory": m}]}, "slope"]}}},
    {change: {"by": {"times": [{"neg": {"param": "rate"}}, {"memory": m}]}}}]}
mom = {"language": "0.4", "name": "momentum", "network": {"layout": "single", "hidden_squash": "tanh"}, "params": {"rate": 0.1},
       "setup": SETUP2, "memory": {"m": {"on": "connection"}, "mb": {"on": "node"}},
       "kernels": {"mom_connection": mom_k("connection", "change_weight", "m"), "mom_node": mom_k("node", "change_bias", "mb")},
       "rules": [{"when": "always", "do": [{"apply": {"kernel": "mom_connection", "over": "existing"}},
                                           {"apply": {"kernel": "mom_node", "over": "computing"}}]}, STOP]}

# 4. a rule that uses no error signal: Oja's rule. Each strength moves toward how often its two ends are on together,
#    pulled back by how strongly its far end is on. It reads the activity at the two ends and its own strength only.
oja = {"language": "0.4", "name": "oja-no-error-signal", "network": {"layout": "single", "hidden_squash": "tanh"}, "params": {"rate": 0.2},
       "setup": SETUP2,
       "kernels": {"oja": {"item": "connection", "do": [{"change_weight": {"by": {"times": [{"param": "rate"}, {"plus": [
           "coactivity", {"neg": {"times": ["weight", {"at": ["dst", "mean_sq"]}]}}]}]}}}]}},
       "rules": [{"when": {"every": 1}, "do": [{"apply": {"kernel": "oja", "over": "existing"}}]}]}

for s in (gd, adam, mom, oja):
    (D / f"local-{s['name']}.json").write_text(json.dumps(s, indent=1))
    print(s["name"])
