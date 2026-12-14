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
 P("pointer:minus_group", "held_f", "<", than="pointer:k05", times=0.5),
 P("largest4:minus_max", "conns", ">", than="largest4:k05", times=1.25),
 P("all:minus_eq", "conns", "<=", than="all:k05", times=1.25),
 P("all:minus_mask", "conns", "<=", than="all:k05", times=1.25),
 P("all:minus_eq", "fit", ">=", 0.9, stat="mean"),
 P("all:minus_mask", "fit", ">=", 0.9, stat="mean"),
]
arms = {"k05": "all nine kinds, charge 0.5 (from kinds002)"}
arms.update({f"minus_{k}": f"all kinds except '{k}', charge 0.5" for k in ["prod","gate","mask","group","max","eq","div","run","add"] if k != "add"})
protocol.register(dict(id="kinds003-leave-one-kind-out", agent="kinds",
 question="What is lost when each kind of neuron is taken off the menu of the growth rule (adding neurons always stay)?",
 hypothesis="Kinds 'group' and 'max' are each needed by exactly one task: without the group the rule cannot answer held-back pointer questions (share right falls below half of what it is with the whole menu), and without max the largest-of-four network needs at least a quarter more connections per answer. The equality neuron and the input-wise hard gate are not needed: removing either leaves the connections per answer over all nine tasks within a quarter and at least 90 percent of runs learning every training question. (Written after kinds001 was reported on 5 seeds, which shows group and max are alone on their home tasks and that eq and mask never gave a smaller network; written before any kinds003 run.)",
 prediction={"all": pred}, arms=arms, tasks=["sumdiff","compare","calc","B1","B2","pointer","largest4","shapecolour","count8"], representation="as kinds001",
 seeds=[9100,9101,9102,9103], budget={"lr":0.03,"weight_decay":0.01,"wait":200,"trial_steps":150,"max_parts":12,"max_steps":9000,"slice_fraction":0.1,"kappa":0.5},
 components={}, notes="Four seeds only (time). The kinds002 arm k05 runs six seeds; medians are compared.",
 command="taskset -c 2 .venv/bin/python growing_networks/work/kinds/k002_rule.py --seeds 9100 9101 9102 9103 --tag k003 --arms minus_prod ... minus_run", script="growing_networks/work/kinds/k002_rule.py"))
print("registered")
