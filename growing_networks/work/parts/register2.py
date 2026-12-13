import sys; sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
def P(arm, measure, op, value=None, than=None, times=1.0):
    d = {"measure": measure, "arm": arm, "is": op}
    if than: d["than_arm"] = than; d["times"] = times
    else: d["value"] = value
    return d
protocol.register(dict(id="parts004-slice-of-another-kind", agent="parts",
 question="Does it matter what the checking slice is made of: a random quarter of the training questions, or a whole second held-back pairing?",
 hypothesis="A random slice of calculator or pointer questions repeats pairings seen in training, so it cannot tell a part that reuses from one that memorises. A slice made of a second held-back pairing (operator == b + shift + 1 on the calculator; answer == pointer + shift + 1 on the pointer task) can. So on the pointer task the slice-scored rule picks a softmax group on at least 8 of 10 runs; on the calculator the held-back accuracy stays at the commonest-answer level (no part reads that pairing), so the slice does not raise it more than 1.2 times over the work-only rule at the same fit set. (No pilot.)",
 prediction={"all": [P("pointer:full_slice_pair", "has_group", ">=", 1), P("pointer:full_slice_pair", "fit", ">=", 1),
                     P("calc:full_slice_pair", "held_f", "<=", than="calc:full_work_pair", times=1.2)]},
 arms={"full_work_pair": "menu of four parts, work score, the second pairing taken out of training and unused", "full_slice_pair": "same, the score also reads the loss fall on the second pairing"},
 tasks=["calc", "pointer"], seeds=list(range(9100, 9110)), budget={"lr": 0.03, "weight_decay": 0.01, "wait": 200, "trial_steps": 150, "max_parts": 12, "max_steps": 9000},
 components={}, representation="calculator and pointer one-hot layouts of work/squeeze/sq.py", notes="held_f: held-back accuracy if learned, else 0.",
 command="taskset -c 2 .venv/bin/python growing_networks/work/parts/run_pair.py", script="growing_networks/work/parts/run_pair.py"))
print("ok")
