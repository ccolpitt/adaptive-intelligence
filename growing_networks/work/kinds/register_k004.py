import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
def P(arm, measure, op, value=None, than=None, times=1.0, stat=None):
    d = {"measure": measure, "arm": arm, "is": op}
    if than: d["than_arm"] = than; d["times"] = times
    else: d["value"] = value
    if stat: d["stat"] = stat
    return d
pred = [
 P("all:set_prod_group_max", "fit", ">=", 0.9, stat="mean"),
 P("all:set_prod_group_max", "conns", "<=", than="all:addonly", times=1.0),
 P("pointer:set_prod_group_max", "held_f", ">=", 0.9),
 P("largest4:set_prod_group_max", "conns", "<", than="largest4:addonly", times=0.9),
 P("largest4:set_prod_group", "conns", ">", than="largest4:set_prod_group_max", times=1.25),
 P("all:set_prod_group_max", "conns", "<=", than="all:k05", times=1.0),
 P("all:set_prod_group_max", "nkinds", "<=", 2, stat="mean"),
]
arms = {"addonly": "adding only", "k05": "all nine kinds, charge 0.5",
        "set_prod_group_max": "menu: adding, product, softmax group, max (four kinds)", "set_prod_group": "adding, product, group (three kinds)",
        "set_prod_group_max_run": "adding, product, group, max, running total (five kinds)", "set_prod_group_max_mask": "adding, product, group, max, input-wise hard gate (five kinds)"}
protocol.register(dict(id="kinds004-smallest-set", agent="kinds",
 question="Is there a set of four kinds of neuron (ordinary adding neuron and three more) with which the growth rule learns every task as small as it does with the whole menu?",
 hypothesis="From kinds001 (5 seeds) and kinds003 (4 seeds), both seen: the product neuron is needed for bracket task 2 (without it 0 of 4 runs learned), the softmax group for the pointer task (held-back share 0.00 without it against 1.00), and the maximum neuron makes largest-of-four small when it is the first part chosen. The rule on the whole menu is worse than on a smaller one on some tasks (largest-of-four: 67 connections with all kinds, 21 without the running total) because a 150-step trial cannot tell kinds apart. So a menu of adding + product + group + max (four kinds) gives networks no larger in median than adding-only over all nine tasks (63 connections), at least 0.9 of runs learning every training question, a network at most 2 distinct kinds on average, the held-back pointer questions answered (0.9 or more), a largest-of-four network at most 0.9 times the adding-only connections, and at least a quarter bigger largest-of-four networks when max is removed. The four-kind menu is no larger in median than the nine-kind menu.",
 prediction={"all": pred}, arms=arms, tasks=["sumdiff","compare","calc","B1","B2","pointer","largest4","shapecolour","count8"], representation="as kinds001", seeds=list(range(9100,9106)),
 budget={"lr":0.03,"weight_decay":0.01,"wait":200,"trial_steps":150,"max_parts":12,"max_steps":9000,"slice_fraction":0.1,"kappa":0.5},
 components={}, notes="Six seeds (time). addonly and k05 rows come from kinds002 on the same seeds. Judged on connections per answer (size of the network when answering).",
 command="taskset -c 2 .venv/bin/python growing_networks/work/kinds/k002_rule.py --seeds 9100 9101 9102 9103 9104 9105 --tag k004 --arms set_prod_group_max set_prod_group set_prod_group_max_run set_prod_group_max_mask", script="growing_networks/work/kinds/k002_rule.py"))
print("registered")
