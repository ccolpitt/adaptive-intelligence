"""Expressibility check: growth's gr002 rules (gate, big init) written as strategies,
compared with growth's own Python (growing_networks/work/growth/grow.py)."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "growing_networks/work/growth"))
import numpy as np
from growing_networks.work.language import gnlang
import grow as G
from growing_networks.core import tasks, representations

HERE = Path(__file__).parent
base = gnlang.load(HERE / "strategies/grow-when-stuck.json")

def variant(window=200, gate=False, scale=0.1):
    s = json.loads(json.dumps(base)); s["name"] = f"grow w{window} gate{gate} scale{scale}"
    g = s["rules"][2]
    conds = [{"stalled": {"window": window, "drop": 0.01}}, {"not": {"mastered": "current"}},
             {"<": [{"size": "hidden"}, 6]}]
    if gate:
        conds.append({"not": {"all": [{">": [{"slope_norm_allowed": "current"}, 1e-8]},
                                      {">": [{"slope_norm_allowed": "current"},
                                             {"times": [1.05, {"ago": {"of": "slope_norm_allowed", "steps": 50}}]}]}]}})
    g["when"] = {"all": conds}
    g["do"][0]["add_node"]["strength"] = {"normal": scale}
    return s

if __name__ == "__main__":
    arms = {"control_g000": dict(window=200), "big_init": dict(window=200, scale=1.0),
            "gate": dict(window=100, gate=True), "gate_big_init": dict(window=100, gate=True, scale=1.0)}
    bad = 0; n = 0
    for arm, kw in arms.items():
        s = variant(**kw)
        for t in ("and", "or", "same", "different"):
            for seed in range(20):
                task = tasks.BY_NAME[t]
                res = gnlang.run(s, [task], representations.SIGNED, seed, {"steps": 5000})
                net, steps, _ = G.train(task, np.random.default_rng(seed), window=kw["window"],
                                        gate_escape=kw.get("gate", False), init_scale=kw.get("scale", 0.1))
                same = (res["steps_to_mastery"] == steps and res["hidden"] == net.n_hidden
                        and res["network"] == net.to_dict())
                n += 1; bad += not same
    print(f"growth gr002 arms written as strategies: {n - bad}/{n} runs identical to growth's Python (steps, hidden, final network)")


def check_aligned(seeds=range(10), names=("same", "different", "same_ab", "parity3")):
    """gr005's aligned node (cascade-style candidate training) as a strategy vs growth's Python."""
    import ma
    s = variant(window=100, gate=True)
    s["name"] = "grow-aligned"
    s["rules"][2]["do"] = [{"add_node": {"aligned": {"restarts": 24, "steps": 80, "rate": 0.5, "out_scale": 0.1}}}]
    s["rules"][0]["do"][0]["change_weight"]["by"]  # (learner unchanged)
    bad = n = 0
    for tn in names:
        task = tasks.BY_NAME.get(tn) or ma.ALL3[tn]
        for seed in seeds:
            res = gnlang.run(s, [task], representations.SIGNED, seed, {"steps": 3000})
            rng = np.random.default_rng(seed)
            net = ma.fresh(task.n_inputs, 1, rng)
            st = ma.train_mt(net, {0: task}, rng, max_steps=3000, aligned=True)
            same = res["steps_to_mastery"] == st and res["network"] == net.to_dict()
            n += 1; bad += not same
    print(f"aligned node written as a strategy: {n - bad}/{n} runs identical to growth's Python")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "aligned":
    check_aligned()


def prune_strategy(connections):
    """gr007 'grow freely, then remove what is idle', written as a strategy."""
    s = json.loads(json.dumps(base))
    s["name"] = "grow-then-prune" + ("-connections" if connections else "")
    learner = s["rules"][0]
    s["rules"][2]["when"] = {"all": [{"stalled": {"window": 200, "drop": 0.01}}, {"not": {"mastered": "current"}},
                                     {"<": [{"size": "hidden"}, 6]}]}
    s["rules"][2]["do"][0]["add_node"]["connect_from"] = {"union": ["inputs", "hidden"]}
    stop = s["rules"][1]
    s["rules"] = [learner, s["rules"][2]]
    attempt = lambda over, item_action: {"attempt": {"over": over, "try": [item_action], "rules": [learner],
                                                      "steps": 300, "repeat": True}}
    s["rules"].append({"when": {"mastered": "current"}, "do": [attempt(
        {"of": "hidden", "sorted": "dependence"}, {"remove_node": {"on": "item"}})]})
    if connections:
        s["rules"].append({"when": {"mastered": "current"}, "do": [attempt(
            {"of": "existing", "sorted": "abs_weight"}, {"remove_connection": {"on": "item"}})]})
    s["rules"].append(stop)
    return s


def check_prune(seeds=range(500, 506), names=("same", "different", "and", "or")):
    import gr007_prune as P
    bad = n = 0
    for connections in (False, True):
        s = prune_strategy(connections)
        arm = "remove_nodes_and_connections" if connections else "remove_nodes"
        for tn in names:
            task = P.TASKS[tn]
            for seed in seeds:
                res = gnlang.run(s, [task], representations.SIGNED, seed, {"steps": 5000})
                rng = np.random.default_rng(seed)
                net = P.fresh(task.n_inputs, 1, rng)
                st = P.train_mt(net, {0: task}, rng, window=200, gate=False, scale=0.1)
                if st is not None:
                    net = P.prune(net, task, connections=connections)
                ok = res["network"] == net.to_dict()
                if not ok and n < 40:
                    print("  differs:", tn, seed, arm, res["hidden"], net.n_hidden, res["connections"], net.n_connections,
                          res["stop"], st)
                n += 1; bad += not ok
    print(f"grow-then-prune written as a strategy: {n - bad}/{n} runs give growth's exact network")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "prune":
    check_prune()
