import sys; sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
def P(arm, measure, op, value=None, than=None, times=1.0):
    d = {"measure": measure, "arm": arm, "is": op}
    if than: d["than_arm"] = than; d["times"] = times
    else: d["value"] = value
    return d
protocol.register(dict(id="parts006-slice-control", agent="parts",
 question="Is the gain the slice score gives on shape-colour (and sums) due to the slice holding questions the network was not trained on, or only to the extra loss term?",
 hypothesis="If the held-back nature of the slice matters, a 'slice' of questions that are also trained on (so no information about unseen questions) gives no gain: its held-back accuracy on shape-colour is at most 1.2 times that of the work-only rule on all training questions (parts001 full_work arm), and on sums as well. (No pilot.)",
 prediction={"all": [P("shapecolour:slice_ctl", "held_f", "<=", than="shapecolour:full_work", times=1.2), P("sumdiff:slice_ctl", "held_f", "<=", than="sumdiff:full_work", times=1.2)]},
 arms={"slice_ctl": "slice score with a random quarter of the training questions that are also trained on", "full_work": "work score, all training questions (parts001 rows)"},
 tasks=["shapecolour", "sumdiff", "compare", "calc"], seeds=list(range(9100, 9110)), budget={"lr": 0.03, "weight_decay": 0.01, "wait": 200, "trial_steps": 150, "max_parts": 12, "max_steps": 9000},
 components={}, representation="as parts001", notes="held_f = held-back accuracy if learned, else 0.", command="taskset -c 2 .venv/bin/python growing_networks/work/parts/run_ctl.py", script="growing_networks/work/parts/run_ctl.py"))
print("ok")
