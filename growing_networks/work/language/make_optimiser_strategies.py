"""Writes the six optimisers of section 7 of wiki/Formal definitions.md as strategies (language 0.5): strategies/opt-*.json.
Each is a kernel applied to every connection (updates its weight) and every non-input node (updates its bias), with rule state
(`memory` in the file, the older spelling that still works) held per connection and per node. Nothing else is in them.
    .venv/bin/python growing_networks/work/language/make_optimiser_strategies.py
"""
import json
from pathlib import Path
D = Path(__file__).parent / "strategies"
P = lambda n: {"param": n}
T = lambda *a: {"times": list(a)}
PL = lambda *a: {"plus": list(a)}
NEG = lambda a: {"neg": a}
DIV = lambda a, b: {"div": [a, b]}
M = lambda n: {"memory": n}
ONE_MINUS = lambda a: PL(1, NEG(a))
G = "slope"          # the gradient of the loss with respect to this weight or bias

SETUP = [{"when": "always", "do": [
    {"add_connection": {"on": {"pairs": {"from": "inputs", "to": "outputs"}}, "strength": {"normal": 0.3}}},
    {"add_node": {"connect_from": "inputs", "connect_to": "outputs", "strength": {"normal": 0.7}}},
    {"add_node": {"connect_from": "inputs", "connect_to": "outputs", "strength": {"normal": 0.7}}},
    {"add_node": {"connect_from": "inputs", "connect_to": "outputs", "strength": {"normal": 0.7}}}]}]


def kernel(item, change, value, sfx, opt):
    """The actions of one optimiser for one kind of item. `value` is what the weight decay acts on (weight or bias)."""
    m, v = "m" + sfx, "v" + sfx
    ema_m = {"remember": {"name": m, "to": PL(T(P("b1"), M(m)), T(ONE_MINUS(P("b1")), G))}}
    ema_v = {"remember": {"name": v, "to": PL(T(P("b2"), M(v)), T(ONE_MINUS(P("b2")), {"pow": [G, 2]}))}}
    corr = lambda b: ONE_MINUS({"pow": [P(b), "step"]})
    if opt == "gradient_descent":
        pre, delta = [], NEG(T(P("rate"), G))
    elif opt == "momentum":
        pre = [{"remember": {"name": m, "to": PL(T(P("b1"), M(m)), G)}}]
        delta = NEG(T(P("rate"), M(m)))
    elif opt == "rmsprop":
        pre = [{"remember": {"name": v, "to": PL(T(P("b2"), M(v)), T(ONE_MINUS(P("b2")), {"pow": [G, 2]}))}}]
        delta = NEG(T(P("rate"), DIV(G, PL({"sqrt": M(v)}, P("eps")))))
    elif opt in ("adam", "adamw"):
        pre = [ema_m, ema_v]
        delta = NEG(T(P("rate"), DIV(DIV(M(m), corr("b1")), PL({"sqrt": DIV(M(v), corr("b2"))}, P("eps")))))
        if opt == "adamw":
            delta = PL(delta, NEG(T(P("rate"), P("decay"), value)))
    elif opt == "sign_descent":
        pre, delta = [], NEG(T(P("rate"), {"sign": G}))
    else:
        raise ValueError(opt)
    return {"item": item, "do": pre + [{change: {"by": delta}}]}


PARAMS = {
    "gradient_descent": {"rate": 0.5},
    "momentum": {"rate": 0.1, "b1": 0.9},
    "rmsprop": {"rate": 0.01, "b2": 0.99, "eps": 1e-8},
    "adam": {"rate": 0.01, "b1": 0.9, "b2": 0.999, "eps": 1e-8},
    "adamw": {"rate": 0.01, "b1": 0.9, "b2": 0.999, "eps": 1e-8, "decay": 0.05},
    "sign_descent": {"rate": 0.01},
}
STATE = {"gradient_descent": [], "sign_descent": [], "momentum": ["m"], "rmsprop": ["v"], "adam": ["m", "v"], "adamw": ["m", "v"]}


def build(opt):
    mem = {}
    for s in STATE[opt]:
        mem[s] = {"on": "connection"}
        mem[s + "b"] = {"on": "node"}
    s = {"language": "0.5", "name": "optimiser-" + opt.replace("_", "-"),
         "network": {"layout": "single", "hidden_squash": "tanh"}, "params": PARAMS[opt], "setup": SETUP}
    if mem:
        s["memory"] = mem
    s["kernels"] = {"w": kernel("connection", "change_weight", "weight", "", opt),
                    "b": kernel("node", "change_bias", "bias", "b", opt)}
    s["rules"] = [{"when": "always", "do": [{"apply": {"kernel": "w", "over": "existing"}},
                                            {"apply": {"kernel": "b", "over": "computing"}}]}]
    return s


if __name__ == "__main__":
    for o in PARAMS:
        (D / f"opt-{o.replace('_', '-')}.json").write_text(json.dumps(build(o), indent=1) + "\n")
        print("wrote", o)
