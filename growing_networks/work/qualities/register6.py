import sys; sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
SEEDS = list(range(12350, 12370))
protocol.register(dict(
 id="q06-early-signal-confirmation", agent="qualities",
 question="In 20 new random starts (the cells of q04), is the size of the first-layer weights when the target is learned (smaller is better) a better early predictor of breadth than world-model excess, held-back accuracy, exposures to learn, or the participation ratio?",
 hypothesis="In q02 (analysis q03), after the registered comparison held, a post-hoc look showed that minus the first-layer weight size correlated with breadth at 0.58, 0.07, 0.34 and 0.49 in the four task sets (median 0.42), against a median of 0.03 for world-model excess, 0.16 for held-back accuracy, 0.21 for exposures and 0.24 for the participation ratio (absolute values). The reason I would give: small weights mean a network that has not saturated and so can still change to learn a new task, and a grown network with weight decay has them. This is a post-hoc finding and q04 is data it has not seen. I expect it to repeat: the median absolute correlation with breadth over the four sets at least 0.3 and larger than world-model excess, held-back accuracy, exposures, and participation ratio.",
 prediction={"all": [{"measure": "abs_rho_breadth", "arm": "wnorm", "is": ">=", "value": 0.3},
                     {"measure": "abs_rho_breadth", "arm": "wnorm", "is": ">", "than_arm": "Mx", "times": 1.0},
                     {"measure": "abs_rho_breadth", "arm": "wnorm", "is": ">", "than_arm": "G", "times": 1.0},
                     {"measure": "abs_rho_breadth", "arm": "wnorm", "is": ">", "than_arm": "E_T", "times": 1.0},
                     {"measure": "abs_rho_breadth", "arm": "wnorm", "is": ">", "than_arm": "PR", "times": 1.0}]},
 arms={"Mx": "world-model excess when the target is learned", "M_mid": "same at half-learned", "G": "held-back accuracy", "E_T": "exposures to learn the target", "PR": "participation ratio", "wnorm": "minus the first-layer weight size"},
 tasks=["cells of q04"], representation="as q02", seeds=SEEDS, budget={"note": "analysis only"}, follows=["q03-early-signal", "q04-replication-of-q02"],
 command="cd . && OMP_NUM_THREADS=1 taskset -c 3 .venv/bin/python growing_networks/work/qualities/analyse.py q04", script="growing_networks/work/qualities/analyse.py", components={},
 notes="Registered while q04 was running, before any q04 result was read."))
print("ok")
