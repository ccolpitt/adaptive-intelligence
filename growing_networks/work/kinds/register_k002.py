import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
SEEDS = list(range(9100, 9110))
def P(arm, measure, op, value=None, than=None, times=1.0, stat=None):
    d = {"measure": measure, "arm": arm, "is": op}
    if than: d["than_arm"] = than; d["times"] = times
    else: d["value"] = value
    if stat: d["stat"] = stat
    return d
pred = [
 P("all:k05", "nkinds", "<=", than="all:k0", times=0.8),
 P("all:k05", "fit", ">=", 0.9, stat="mean"),
 P("all:k05", "conns", "<=", than="all:k0", times=1.1),
 P("pointer:k05", "has_group", ">=", 1),
 P("largest4:k05", "has_max", ">=", 1),
 P("count8:k05", "has_run", ">=", 1),
 P("calc:k05", "has_prod", ">=", 1),
 P("all:k05", "nkinds", "<=", 2),
]
arms = {"k05": "growth rule, menu of all nine kinds, each trial's score divided by (1 + 0.5) if its kind is not yet in the network",
        "k0": "same menu, no charge", "addonly": "adding neurons only (the plain growth rule)"}
protocol.register(dict(id="kinds002-charge-per-kind", agent="kinds",
 question="Given the whole menu of nine kinds of neuron, and a charge on each distinct kind a network contains, which kinds does the growth rule keep, and does the charge shrink the number of kinds without making networks bigger or less accurate?",
 hypothesis="Finding N3 showed that a growth rule scored on speed alone picks shortcuts, and parts (round nine) showed a checking slice of training questions repairs some of that. Without a charge, the rule on a nine-kind menu uses many kinds per network, because each stall tries every kind. A charge of one half of a trial's work-score for a kind not yet in the network lowers the median number of distinct kinds per network to at most 0.8 of the uncharged rule, keeps at least 0.9 of all runs learning every training question, and leaves the connections per question within 1.1 times of the uncharged rule. The kind picked is still the home kind of the task: softmax group on the pointer task, max on largest-of-four, running total on counting, product on the calculator. Over all nine tasks the median network contains at most two distinct kinds. (A pilot on seed 9000 of the uncharged rule on every task showed the code runs; its choices were seen before writing this.)",
 prediction={"all": pred}, arms=arms, tasks=["sumdiff","compare","calc","B1","B2","pointer","largest4","shapecolour","count8"],
 representation="as kinds001", seeds=SEEDS,
 budget={"lr":0.03,"weight_decay":0.01,"wait":200,"trial_steps":150,"max_parts":12,"max_steps":9000,"slice_fraction":0.1,"kappa":0.5},
 components={}, notes="Arms 'all:<arm>' pool every task and seed (90 runs); 'task:<arm>' is one task (10 runs). fit = 1 if every non-slice training question is right. nkinds = number of distinct kinds in the final network; has_X = 1 if it contains kind X. A tenth of the training questions is taken out of fitting and used in the score (never a held-back test question).",
 command="taskset -c 2 .venv/bin/python growing_networks/work/kinds/k002_rule.py --arms k05 k0 addonly", script="growing_networks/work/kinds/k002_rule.py"))
print("registered")
