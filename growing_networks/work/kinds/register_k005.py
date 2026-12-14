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
 P("all:bun_prod_group_max__prod-gate__eq-prod__div-gate", "conns", "<=", than="all:set_prod_group_max", times=0.9),
 P("all:bun_prod_group_max__prod-gate__eq-prod__div-gate", "work", "<=", than="all:set_prod_group_max", times=1.0),
 P("all:bun_prod_group_max__prod-gate__eq-prod__div-gate", "fit", ">=", 0.9, stat="mean"),
]
protocol.register(dict(id="kinds005-bundles", agent="kinds",
 question="Do three small bundles of connected neurons, the three pairs of kinds that sit together most often in the networks the rule built, make networks smaller or learning cheaper when the rule may add each in one step?",
 hypothesis="In the 164 networks of kinds002 (seen before writing), the pairs of kinds that sit together in one network on the most different tasks are equality+product (5 tasks), gate+product (4 tasks, 28 runs) and divide+gate (4 tasks). Written as bundles 'a>b' (kind a in layer 1; kind b in layer 2, reading the inputs and a's output; added in one step; its description charged once per network): product>gate, equality>product, divide>gate. If a bundle is more than the sum of two separate additions then offering the three bundles alongside the four-kind menu (adding, product, group, max) makes the median network at most 0.9 times as many connections per answer and the billed work no larger than without them, with at least 0.9 of runs learning every training question. My expectation is weaker than that: bundles whose parts mostly co-occur by chance (the rule adds kinds one at a time anyway) do not beat the same menu without them.",
 prediction={"all": pred}, arms={"set_prod_group_max": "adding, product, group, max (kinds004)", "bun_prod_group_max__prod-gate__eq-prod__div-gate": "the same menu plus bundles product>gate, equality>product, divide>gate"},
 tasks=["sumdiff","compare","calc","B1","B2","pointer","largest4","shapecolour","count8"], representation="as kinds001", seeds=list(range(9100,9105)),
 budget={"lr":0.03,"weight_decay":0.01,"wait":200,"trial_steps":150,"max_parts":12,"max_steps":9000,"slice_fraction":0.1,"kappa":0.5},
 components={}, notes="Five seeds (time). Control arm rows come from kinds004 on seeds 9100-9104. Bundle score per task = number of different tasks on which the rule chose it (counted from the chosen list of every run).",
 command="taskset -c 2 .venv/bin/python growing_networks/work/kinds/k002_rule.py --seeds 9100 9101 9102 9103 9104 --tag k006 --arms bun_prod_group_max__prod-gate__eq-prod__div-gate", script="growing_networks/work/kinds/k002_rule.py"))
print("registered")
