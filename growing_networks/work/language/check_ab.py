"""Expressibility check: growth's gr003 'learn A then B on one network' arms
(plain, protect_freeze, grow_frozen) written as strategies, compared with growth's Python.
    taskset -c 11 .venv/bin/python growing_networks/work/language/check_ab.py
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "growing_networks/work/growth"))
import numpy as np
from growing_networks.work.language import gnlang
from growing_networks.core import representations

HERE = Path(__file__).parent
LEARNER = gnlang.load(HERE / "strategies/grow-when-stuck.json")["rules"][0]
ALIGNED = {"add_node": {"aligned": {"restarts": 24, "steps": 80, "rate": 0.5, "out_scale": 0.1,
                                    "connect_all": True}}}
GATE = {"not": {"all": [
    {">": [{"slope_norm_allowed": "current"}, 1e-8]},
    {">": [{"slope_norm_allowed": "current"},
           {"times": [1.05, {"ago": {"of": "slope_norm_allowed", "steps": 50}}]}]}]}}


def freeze_incoming(which):
    return [{"change_plasticity": {"on": {"pairs": {"from": "all", "to": which}, "which": "existing"}, "by": -1.0}},
            {"change_bias_plasticity": {"on": which, "by": -1.0}}]


def ab_strategy(arm):
    grow = {"when": {"all": [{"stalled": {"window": 100, "drop": 0.01}}, {"not": {"mastered": "current"}},
                             {"<": [{"size": "hidden"}, 6]}, GATE]},
            "do": [ALIGNED]}
    protect = {"of": "hidden", "where": [{"dependence": "old"}, ">", 0.0]}
    on_switch = {"plain": [], "protect_freeze": freeze_incoming(protect),
                 "grow_frozen": freeze_incoming("hidden") + [ALIGNED]}[arm]
    advance = {"when": {"all": [{"mastered": "current"}, {"==": [{"tasks_left": None}, 1]}]},
               "do": [{"introduce_next_task": {}}] + on_switch}
    stop = {"when": {"all": [{"mastered": "current"}, {"==": [{"tasks_left": None}, 0]}]},
            "do": [{"stop": "mastered"}]}
    return {"language": "0.2", "name": "A-then-B-" + arm, "version": "0.1",
            "network": {"layout": "per_task_outputs", "hidden_squash": "tanh"},
            "setup": [{"when": "always", "do": [{"add_connection": {
                "on": {"pairs": {"from": "inputs", "to": "outputs"}}, "strength": {"normal": 0.1}}}]}],
            "rules": [LEARNER, advance, stop, grow]}


def check_ab(seeds=range(300, 306), pairs=(("same_ab", "parity3"), ("same_ab", "same_bc"))):
    import gr003_second_skill as G3, ma
    bad = n = 0
    for arm in ("plain", "protect_freeze", "grow_frozen"):
        s = ab_strategy(arm)
        for A, B in pairs:
            for seed in seeds:
                for tryk in range(6):   # growth retries A with a new random stream until it works
                    rng = np.random.default_rng(seed * 100 + tryk)
                    net = ma.fresh(3, 2, rng)
                    if ma.train_mt(net, {0: ma.ALL3[A]}, rng, aligned=True, connect_all=True) is not None:
                        break
                ref = G3.run(arm, A, B, seed)
                res = gnlang.run(s, [ma.ALL3[A], ma.ALL3[B]], representations.SIGNED, seed * 100 + tryk,
                                 {"steps": 8000})
                ok = (res["hidden"] == ref["hidden"] and res["final_scores"][A] == ref["a_kept"]
                      and res["final_scores"][B] == ref["b_score"])
                n += 1; bad += not ok
                if not ok:
                    print("  differs", arm, A, B, seed, res["hidden"], ref["hidden"],
                          res["final_scores"][A], ref["a_kept"], res["stop"])
    print(f"A-then-B arms as strategies: {n - bad}/{n} runs match growth's hidden count, A kept and B score")


if __name__ == "__main__":
    check_ab()
