import sys; sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
rec = [r for r in protocol.experiments().values() if r["registered"]["id"] == "q02-qualities-by-way-of-teaching"][0]["registered"]
SEEDS = list(range(12350, 12370))
d = {k: rec[k] for k in ("question", "hypothesis", "prediction", "arms", "tasks", "representation", "budget", "components")}
d.update(id="q04-replication-of-q02", agent="qualities", seeds=SEEDS, script="growing_networks/work/qualities/cell.py",
 command="cd . && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 3 .venv/bin/python -W ignore growing_networks/work/qualities/exp.py run --out q04 --seeds " + " ".join(map(str, SEEDS)),
 follows=["q02-qualities-by-way-of-teaching"],
 notes="Registered before any result of q02 was read (q02 had produced one random start of 10 when this was written). Same code, same six predictions as q02, on 20 other random starts (12350 to 12369), to check whether the link between world-model score and breadth found or not found in q02 repeats. " + rec.get("notes", "")[:200])
d["question"] = "Does q02 repeat on 20 other random starts? " + d["question"]
protocol.register(d); print("ok")
