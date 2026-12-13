import sys; sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
def P(arm, measure, op, value=None, than=None, times=1.0):
    d = {"measure": measure, "arm": arm, "is": op}
    if than: d["than_arm"] = than; d["times"] = times
    else: d["value"] = value
    return d
protocol.register(dict(id="parts005-longer-trial", agent="parts",
 question="Does a longer trial (600 steps, not 150) let the rule tell parts apart better, so that on shape-colour it stops choosing product neurons?",
 hypothesis="A 150-step trial favours the part whose loss falls fastest, which on shape-colour is the product neuron that uses the colour shortcut. A 600-step trial lets the shortcut show up as a worse loss on the slice, so with the slice score the rule answers at least 0.75 of held-back shape-colour questions (the single-part gate pick at the same fit set answers 0.77), and with the work score alone it still does not (below 0.6). It costs more: the billed work is at least 1.5 times that of the 150-step slice rule. (Pilot: none.)",
 prediction={"all": [P("shapecolour:slice_t600", "held_f", ">=", 0.75), P("shapecolour:work_t600", "held_f", "<", 0.6),
                     P("shapecolour:slice_t600", "work", ">=", than="shapecolour:full_slice", times=1.5)]},
 arms={"work_t600": "four-part menu, work score, 600-step trial, quarter taken out", "slice_t600": "same with the slice score", "full_slice": "the parts001 arm with a 150-step trial (read from the parts001 rows)"},
 tasks=["shapecolour", "sumdiff", "calc", "compare", "pointer"], seeds=list(range(9100, 9110)), budget={"lr": 0.03, "weight_decay": 0.01, "wait": 200, "trial_steps": 600, "max_parts": 12, "max_steps": 9000},
 components={}, representation="as parts001", notes="held_f: held-back accuracy if learned, else 0. The full_slice arm is copied from the parts001 rows (same seeds).",
 command="taskset -c 2 .venv/bin/python growing_networks/work/parts/run_trial.py", script="growing_networks/work/parts/run_trial.py"))
print("ok")
