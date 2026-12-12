"""Expressibility check: growth's gr010 stall detectors (fixed and 'scaled to the learning rate') as strategies.
    taskset -c 11 .venv/bin/python growing_networks/work/language/check_detectors.py
The detector run in growth's Python returns 1 if the add-a-node signal fires before the task is mastered
(checked every 10 steps), else 0. Here the signal is a rule whose action is stop with reason 'fired'."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "growing_networks/work/growth"))
from growing_networks.work.language import gnlang
from growing_networks.core import representations, tasks

GATE = lambda H: {"not": {"all": [{">": [{"slope_norm_allowed": "current"}, 1e-8]},
                                   {">": [{"slope_norm_allowed": "current"},
                                          {"times": [1.05, {"ago": {"of": "slope_norm_allowed", "steps": H}}]}]}]}}


def detector(h, scaled):
    W = {"round": {"div": [50, {"param": "rate"}]}} if scaled else 100
    H = {"floor": {"div": [W, 2]}}
    setup = [{"when": "always", "do": [{"add_connection": {"on": {"pairs": {"from": "inputs", "to": "outputs"}},
                                                          "strength": {"normal": 0.1}}}]}]
    for _ in range(h):
        setup.append({"when": "always", "do": [{"add_node": {"connect_from": "inputs", "connect_to": "outputs",
                                                             "strength": {"normal": 0.1}}}]})
    learner = {"when": "always",
               "do": [{"change_weight": {"on": "existing", "by": {"times": [{"neg": {"param": "rate"}}, "slope"]}}},
                      {"change_bias": {"on": "computing", "by": {"times": [{"neg": {"param": "rate"}}, "slope"]}}}]}
    return {"language": "0.2", "name": "detector", "params": {"rate": 0.5}, "network": {"layout": "single"},
            "setup": setup,
            "rules": [learner, {"when": {"mastered": "current"}, "do": [{"stop": "mastered"}]},
                      {"when": {"all": [{"every": 10}, {">": ["step", W]},
                                        {"stalled": {"window": W, "drop": 0.01}}, GATE(H)]},
                       "do": [{"stop": "fired"}]}]}


def main():
    import gr010_detector_rates as D
    same = n = 0
    for det in ("fixed", "scaled"):
        for tn, h in D.SCEN:
            for rate in D.RATES:
                s = detector(h, det == "scaled"); s["params"]["rate"] = rate
                for seed in range(800, 806):
                    ref = D.run(tasks.BY_NAME[tn], h, rate, seed, det)
                    res = gnlang.run(s, [tasks.BY_NAME[tn]], representations.SIGNED, seed, {"steps": int(500 / rate)})
                    n += 1; same += int(res["stop"] == "fired") == ref
    print(f"gr010 detectors as strategies: {same}/{n} runs give the same fired / not fired as growth's Python")

if __name__ == "__main__":
    main()
