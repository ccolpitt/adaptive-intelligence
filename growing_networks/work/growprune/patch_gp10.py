s = open('exp.py').read()
add = '''
CHEAP_P = P_(start="aligned", ncand=4, window=50)
CHEAP_Q = Q_(what="both", node_order="importance", conn_order="weight", retrain=300, conn_retrain=0, first_only=False)
EXPS["gp10"] = dict(
    seeds=list(range(9900, 9912)), tasks=ALL9,
    question="Does the cheaper policy (lined-up neuron from 4 candidates, wait 50 steps, neurons removed by trial with 300 retraining steps, connections removed by trial with no retraining) still reach the proven smallest network on every run of the nine two- and three-input tasks, and how much less compute does it spend than the original policy?",
    hypothesis="Neuron removal needs the retraining test (gp04) but connection removal on an already-pruned network does not, so the cheap policy reaches the smallest network on every run at a small fraction of the original compute. A shorter wait is safe because the lined-up neuron fixes the error within about 5 steps (gp03).",
    arms={"original_policy": (P_(), Q_()), "cheap_policy": (CHEAP_P, CHEAP_Q)},
    prediction={"all": [{"measure": f"at_smallest:{t}", "arm": "cheap_policy", "is": ">=", "value": 1.0, "stat": "min"} for t in ALL9] +
               [{"measure": f"learned:{t}", "arm": "cheap_policy", "is": ">=", "value": 1.0, "stat": "min"} for t in ALL9] +
               [{"measure": "compute:parity3", "arm": "cheap_policy", "is": "<", "than_arm": "original_policy", "times": 0.5}]},
    budget={"max_steps": 5000, "retrain_steps_per_trial": 300, "max_hidden": 6})
'''
i = s.index("def execute(")
s = s[:i] + add + "\n\n" + s[i:]
open('exp.py', 'w').write(s)
print("patched")
