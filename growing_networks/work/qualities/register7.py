import sys; sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
SEEDS = list(range(12370, 12380))
protocol.register(dict(
 id="q07-reader-choice", agent="qualities",
 question="Does the choice of reader (one layer, or a small reader with one hidden layer) change the world-model score enough to change the answer to the owner's hypothesis?",
 hypothesis="The world-model score is read by a one-layer reader. If a quantity is held in the hidden neurons in a way that is not a straight sum (a product of neuron outputs, say), a one-layer reader misses it and q02 under-states the link. I expect the small reader with one hidden layer to score every network higher than the one-layer reader (by at least 0.05 in median), and still to leave the correlation of world-model excess with breadth, inside each task set, below 0.3 in median.",
 prediction={"all": [{"measure": "gain_of_small_reader", "arm": "all", "is": ">=", "value": 0.05},
                     {"measure": "rho_small_reader_breadth_by_set", "arm": "all", "is": "<", "value": 0.3}]},
 arms={"all": "arith and bracket sets, five ways (fixed_alone, related_first, aux_true, grown_alone, control_shuffled_related), 10 starts"},
 tasks=["arith: n_add, add3, add4", "bracket: B1, B2"], representation="as q02", seeds=SEEDS, budget={"as": "q02, plus the reader"}, follows=["q02-qualities-by-way-of-teaching"],
 command="cd . && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 3 .venv/bin/python -W ignore growing_networks/work/qualities/reader_check.py --seeds " + " ".join(map(str, SEEDS)) + " --out q07",
 script="growing_networks/work/qualities/reader_check.py", components={}, notes="Registered while q04 ran. Per-run values of gain_of_small_reader = (excess with the small reader) minus (excess with the one-layer reader)."))
print("ok")
