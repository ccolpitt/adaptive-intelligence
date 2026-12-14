import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
SEEDS = list(range(9100, 9110))
def P(arm, measure, op, value=None, than=None, times=1.0):
    d = {"measure": measure, "arm": arm, "is": op}
    if than: d["than_arm"] = than; d["times"] = times
    else: d["value"] = value
    return d
pred = [
 P("largest4:max", "min_hidden", "<", than="largest4:add", times=0.75),
 P("count8:run", "min_hidden", "<", than="count8:add", times=0.75),
 P("calc:prod", "min_hidden", "<", than="calc:add", times=0.75),
 P("B2:prod", "min_hidden", "<", than="B2:add", times=0.75),
 P("pointer:group", "held", ">=", 0.9),
 P("pointer:add", "held", "<=", 0.1),
 P("shapecolour:mask", "held", ">", than="shapecolour:prod", times=1.2),
 P("compare:eq", "min_hidden", ">=", than="compare:add", times=1.0),
]
arms = {k: f"networks of ceil(n/2) neurons of kind '{k}' and floor(n/2) adding neurons (n = 1..8 hidden); 'add' = adding neurons only" for k in ["add","prod","gate","mask","group","max","eq","div","run"]}
protocol.register(dict(id="kinds001-each-kind-alone", agent="kinds",
 question="For each of nine tasks and each kind of neuron (with ordinary adding neurons always allowed), how small a fixed network learns every training question, and what share of held-back questions does it answer?",
 hypothesis="Each unusual kind has a home task where it makes the smallest network smaller by a quarter or more: the maximum neuron on 'largest of four numbers', the running-total neuron on 'count the inputs that are on', the product neuron on the calculator and on bracket task 2; the softmax group is the only kind that answers held-back pointer questions (finding K5, L2). The input-wise hard gate answers more held-back shape-and-colour questions than the product neuron (finding N3: the product neuron uses the colour shortcut). The equality neuron does not make the comparison task smaller than adding neurons do, because one adding neuron already says which of two digits is larger. Nothing was tuned on these seeds; a pilot on seed 9000 (largest4, count8, B2, pointer, shapecolour) checked only that the code runs.",
 prediction={"all": pred}, arms=arms, tasks=["sumdiff","compare","calc","B1","B2","pointer","largest4","shapecolour","count8"], representation="calculator, pointer, brackets: one-hot inputs; sums and comparisons: three symbols with one shared 4-number vector each; largest4: four numbers scaled to -1..1; count8: eight inputs of +1/-1; shapecolour: shape and colour as 3 bits each",
 seeds=SEEDS, budget={"lr":0.03,"optimizer":"Adam full batch","weight_decay":0.01,"max_steps":2000,"hidden_sizes":[1,2,3,4,5,6,8]},
 components={}, notes="min_hidden = per seed, the smallest hidden-neuron count in 1,2,3,4,5,6,8 at which every training question (a third of all questions are held back, a different third per seed) is answered right; None (counted as infinity) if none up to 8. held = share of held-back questions right at that size (0 if never learned).",
 command="taskset -c 2 .venv/bin/python growing_networks/work/kinds/k001_each_kind.py", script="growing_networks/work/kinds/k001_each_kind.py"))
print("registered")
