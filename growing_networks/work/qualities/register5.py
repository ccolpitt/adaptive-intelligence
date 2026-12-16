import sys; sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
SEEDS = list(range(12300, 12310))
protocol.register(dict(
 id="q05-grown-capacity-control", agent="qualities",
 question="How much of the forward help of the grown networks is knowledge from the related tasks, and how much is only that the network has already grown neurons (so it does not have to wait for growth when a new task comes)?",
 hypothesis="In q02 the grown ways had the highest breadth (mean forward help 0.41 for grown_alone against 0.02 for the large fixed network) but the lowest durability. A grown network taught a new task from nothing must wait (60 steps without progress) before each neuron is added, and a grown network that already has neurons need not, so part of the help may be capacity and not knowledge. The control: the same grown network taught the related tasks with shuffled (false) answers first, a labelled control in a network that is thrown away. I expect the control to keep at least 0.7 of the breadth of the grown network taught true related tasks (so capacity explains most of it). Written after reading q02 results for the fixed ways and seeing the grown-way breadth, before running this arm.",
 prediction={"all": [{"measure": "breadth", "arm": "control_grown_shuffled_related", "is": ">=", "than_arm": "grown_related", "times": 0.7}]},
 arms={"grown_related": "grown network, true related tasks first (taken from q02, the same random starts)", "control_grown_shuffled_related": "CONTROL, thrown-away network: grown network, related tasks first with shuffled answers, then the true target"},
 tasks=["same four task sets as q02"], representation="as q02", seeds=SEEDS, budget={"as": "q02"}, follows=["q02-qualities-by-way-of-teaching"],
 command="cd . && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 3 .venv/bin/python -W ignore growing_networks/work/qualities/exp.py run --out q05 --seeds " + " ".join(map(str, SEEDS)) + " --ways control_grown_shuffled_related",
 script="growing_networks/work/qualities/cell.py", components={}, notes="One way added to cell.py after q02 had run; no other change to the code."))
print("ok")
