import sys; sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
SEEDS = list(range(9100, 9110))
ARM_TEXT = {
 "full_work": "menu of four parts, score = fall in training loss per unit of trial work, all training questions used",
 "full_work_q": "same, a quarter of the training questions taken out (not used by the score)",
 "full_slice": "menu of four parts, score = training-loss fall plus loss fall on the quarter slice, per unit of trial work",
 "person": "only the one part a person would pick for the task (sums, comparisons: adding; calculator: product; pointer: softmax group; shape-colour: hard gate), all training questions",
 "person_q": "same, a quarter taken out",
 "addonly": "adding neurons only, all training questions (the squeeze recipe)"}
common = dict(agent="parts", tasks=["sumdiff", "compare", "calc", "pointer", "shapecolour"], seeds=SEEDS,
  budget={"lr": 0.03, "optimizer": "Adam full batch", "weight_decay": 0.01, "wait": 200, "trial_steps": 150, "max_parts": 12, "max_steps": 9000, "gate_cost": 0.01},
  components={}, representation="language tasks: three symbols, one shared vector of 4 numbers per symbol; calculator and pointer: one-hot; shape-colour: 3 inputs of +1/-1 for shape and 3 for colour")
H = lambda a, m, than=None, times=None, stat="median": dict(measure=m, arm=a, **({"is": ">=", "value": 0}), stat=stat)
def P(arm, measure, op, value=None, than=None, times=1.0):
    d = {"measure": measure, "arm": arm, "is": op}
    if than: d["than_arm"] = than; d["times"] = times
    else: d["value"] = value
    return d
p1 = [P("pointer:full_work", "has_group", ">=", 1), P("calc:full_work", "has_prod", ">=", 1), P("pointer:full_slice", "held_f", ">=", 0.9),
      P("shapecolour:full_slice", "held_f", ">", than="shapecolour:full_work_q", times=1.2),
      P("sumdiff:full_slice", "held_f", ">", than="sumdiff:full_work_q", times=1.2)]
p1 += [P(f"{t}:full_slice", "held_f", ">=", than=f"{t}:person_q", times=0.9) for t in common["tasks"]]
protocol.register(dict(id="parts001-one-rule-five-tasks", question="Can one growth rule with a menu of parts (adding, product, softmax group, hard gate), scored on work and on a checking slice of training questions, build for each kind of task a small network that answers held-back questions, without being told which part the task wants?",
 hypothesis="Scored on work alone the rule picks the cheap part that fits fastest: it finds the softmax group on the pointer task and the product neuron on the calculator, but it also picks product neurons on sums and shape-colour, where they answer fewer held-back questions than adding or gated neurons. Adding the loss fall on a quarter slice of the training questions to the score moves the choice toward parts that answer more held-back questions on sums and shape-colour, and keeps the group on the pointer task. Against the person's single-part pick, the slice-scored rule answers at least 0.9 times as many held-back questions on every task. (Written after a 3-seed pilot on seeds 9000-9002, which are not in the registered seeds.)",
 prediction={"all": p1}, arms=ARM_TEXT, notes="held_f = held-back accuracy of the final network if it learned every training question, else 0. has_group, has_prod = 1 if the final network has at least one such part. Medians over 10 runs. Slice = random quarter of the training questions, never the held-back test questions.",
 command="taskset -c 2 .venv/bin/python growing_networks/work/parts/run_main.py --arms full_work full_work_q full_slice person person_q addonly", script="growing_networks/work/parts/run_main.py", **common))
p2 = []
for t in ("shapecolour", "sumdiff"):
    for f in ("10", "05"):
        p2.append(P(f"{t}:full_slice_{f}", "held_f", "<=", than=f"{t}:full_work_{f}", times=1.2))
a2 = dict(ARM_TEXT, full_work_10="work score, a tenth of training taken out", full_slice_10="slice score, a tenth slice", full_work_05="work score, a twentieth taken out", full_slice_05="slice score, a twentieth slice")
protocol.register(dict(id="parts002-slice-size", question="How big must the checking slice be: a quarter, a tenth or a twentieth of the training questions?",
 hypothesis="The slice only helps when it holds enough questions to tell parts apart. On shape-colour (21 training questions) and sums (67), a tenth or a twentieth slice (2 to 7 questions, and 1 to 3 on shape-colour) gives a held-back accuracy no better than 1.2 times the work-only rule at the same fit set; only the quarter slice beats it.",
 prediction={"all": p2}, arms=a2, notes="Compared with the work-only rule at the same fraction taken out, so the loss of training questions is common to both.",
 command="taskset -c 2 .venv/bin/python growing_networks/work/parts/run_main.py --arms full_work_q full_slice full_work_10 full_slice_10 full_work_05 full_slice_05", script="growing_networks/work/parts/run_main.py", **common))
protocol.register(dict(id="parts003-two-layers", agent="parts", question="Can the same rule, allowed to place a new part after existing ones, find two layers of products for the three-term bracket task B3 (486 questions)?",
 hypothesis="With a menu of adding and product neurons in layer 1 only, the rule does not learn B3 within 12 parts. When it may also place a part in layer 2 (reading the inputs and the layer-1 outputs), it learns B3 on at least 6 of 10 runs, with at least two parts in layer 2, and a product among its parts. (Pilot on seeds 9000 and 9001: 1 of 2 learned.)",
 prediction={"all": [P("two_layers", "fit", ">=", 1), P("one_layer", "fit", "<=", 0), P("two_layers", "n_layer2", ">=", 2), P("two_layers", "has_prod", ">=", 1)]},
 arms={"one_layer": "adding and product, layer 1 only", "two_layers": "adding and product, layer 1 or layer 2", "two_layers_prodonly": "product only, two layers allowed", "one_layer_prodonly": "product only, one layer"},
 tasks=["B3"], seeds=SEEDS, budget={"lr": 0.03, "weight_decay": 0.01, "wait": 200, "trial_steps": 150, "max_parts": 12, "max_steps": 14000},
 components={}, representation="the 25-input bracket layout of work/brackets/data.py; answer = one of 12 values (softmax over the answers, a question counts as right when the largest answer is the right one)",
 notes="Criterion: the largest answer is right on all 486 questions (softmax and cross-entropy), which is weaker than the per-answer-node criterion of rounds six and seven.",
 command="taskset -c 2 .venv/bin/python growing_networks/work/parts/run_layers.py", script="growing_networks/work/parts/run_layers.py"))
print("registered")
