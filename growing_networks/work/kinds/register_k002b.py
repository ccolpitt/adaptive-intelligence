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
 P("all:kap3", "nkinds", "<=", than="all:k05", times=0.8, stat="mean"),
 P("all:kap3", "fit", ">=", 0.9, stat="mean"),
 P("all:kap3", "conns", "<=", than="all:k05", times=1.1),
 P("pointer:kap3", "has_group", ">=", 1),
 P("largest4:kap3", "has_max", ">=", 1),
 P("count8:kap3", "has_run", ">=", 1),
]
protocol.register(dict(id="kinds002b-bigger-charge", agent="kinds",
 question="Is a charge of 0.5 too small to matter, and does a charge of 3 (a new kind must score four times better per unit of work than a kind already in the network) reduce the number of distinct kinds per network without losing the home kind of a task?",
 hypothesis="In kinds002 (6 seeds, seen before writing this) a charge of 0.5 changed almost nothing: the mean number of distinct kinds per network was 1.70 with the charge and 1.65 without it, because the trial scores of different kinds differ by more than a factor of 1.5. A charge of 3 (the score of a kind not yet in the network divided by 4) lowers the mean number of distinct kinds per network to at most 0.8 of the charge-0.5 value, keeps at least 0.9 of runs learning every training question, keeps connections per answer within 1.1 times, and still picks the softmax group on the pointer task, max on largest-of-four and the running total on counting.",
 prediction={"all": pred}, arms={"k05": "charge 0.5 (kinds002)", "kap3": "charge 3", "kap10": "charge 10 (6 seeds)"},
 tasks=["sumdiff","compare","calc","B1","B2","pointer","largest4","shapecolour","count8"], representation="as kinds001", seeds=list(range(9100,9110)),
 budget={"lr":0.03,"weight_decay":0.01,"wait":200,"trial_steps":150,"max_parts":12,"max_steps":9000,"slice_fraction":0.1},
 components={}, notes="Same measures as kinds002.", command="taskset -c 2 .venv/bin/python growing_networks/work/kinds/k002_rule.py --arms kap3 kap10", script="growing_networks/work/kinds/k002_rule.py"))
print("registered")
