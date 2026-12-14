import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
def P(arm, measure, op, value=None, than=None, times=1.0, stat=None):
    d = {"measure": measure, "arm": arm, "is": op}
    if than: d["than_arm"] = than; d["times"] = times
    else: d["value"] = value
    if stat: d["stat"] = stat
    return d
A = "all:bun_prod_group_max__add-prod__max-prod__prod-prod"
pred = [P(A, "conns", "<=", than="all:set_prod_group_max", times=0.9), P(A, "work", "<=", than="all:set_prod_group_max", times=1.0), P(A, "fit", ">=", 0.9, stat="mean"),
        P("B2:bun_prod_group_max__add-prod__max-prod__prod-prod", "conns", "<", than="B2:set_prod_group_max", times=0.9)]
protocol.register(dict(id="kinds006-bundles-from-survivors", agent="kinds",
 question="Bundles taken from the networks the rule built when it may place a neuron after another one (layer 2) from the four-kind-plus-running-total menu: do add>product, max>product and product>product, offered in one step, make networks smaller or learning cheaper?",
 hypothesis="In the 45 networks of the l2 arm (5 seeds, seen before writing) the pairs 'layer-1 kind > layer-2 kind' on the most different tasks are max>product (3 tasks), add>product (2 tasks, 6 runs) and add>add and product>product (2 tasks and 1 task). I take add>product, max>product and product>product, which are the bracket-task and sums pattern of 'a first layer feeds a product layer' (finding on two layers of products, round seven). If offering that pair in one step is better than adding the two neurons separately then, on the four-kind menu, median connections per answer fall to 0.9 of the menu without bundles, billed work does not rise, and bracket task 2 gets 0.9 times the connections. Expectation: not clearly, since the rule already reaches the same networks in two steps.",
 prediction={"all": pred}, arms={"set_prod_group_max": "adding, product, group, max (kinds004)", "bun_prod_group_max__add-prod__max-prod__prod-prod": "same plus bundles add>product, max>product, product>product"},
 tasks=["sumdiff","compare","calc","B1","B2","pointer","largest4","shapecolour","count8"], representation="as kinds001", seeds=list(range(9100,9105)),
 budget={"lr":0.03,"weight_decay":0.01,"wait":200,"trial_steps":150,"max_parts":12,"max_steps":9000,"slice_fraction":0.1,"kappa":0.5},
 components={}, notes="Five seeds; control rows from kinds004 seeds 9100-9104.", command="taskset -c 2 .venv/bin/python growing_networks/work/kinds/k002_rule.py --seeds 9100 9101 9102 9103 9104 --tag k007 --arms bun_prod_group_max__add-prod__max-prod__prod-prod", script="growing_networks/work/kinds/k002_rule.py"))
print("registered")
