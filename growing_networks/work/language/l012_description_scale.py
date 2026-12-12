"""l012: do more training tasks make a new task's description findable? (follow-up to l011)

Per seed: 4 held-out tasks (fixed for the seed) out of the 40; the network (4 learned numbers per task, 16 hidden nodes, one shared
output, 3000 steps, rate 2) is trained on 8, 16, 24, 32 or 36 of the other tasks (nested subsets). Each held-out task: description
found with the network frozen from ALL 8 questions (300 steps from the mean training description); measure: share of the 8 answers right,
averaged over the 4 held-out tasks. Control: the same on a fresh no-description network taught the 8 questions for 300 steps.

    l012_description_scale.py register | run | report [record]
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.work.language import descr as D, sched_tasks as T
from swarm import protocol

HERE = Path(__file__).parent
EXPERIMENT_ID = "l012-more-training-tasks"
SEEDS = list(range(20, 30))
NUMS = T.POOL
NT = len(NUMS)
SIZES = [8, 16, 24, 32, 36]
OUT = HERE / "l012_runs.jsonl"


def one(seed):
    rng = np.random.default_rng(5000 + seed)
    perm = rng.permutation(NT)
    ho, rest = [int(i) for i in perm[:4]], [int(i) for i in perm[4:]]
    row = dict(seed=seed)
    for n in SIZES:
        tr = rest[:n]
        net = D.Net(NT, d=4, hidden=16, seed=seed)
        D.train(net, tr, NUMS, 3000, rate=2.0)
        mean_e = net.E[tr].mean(0)
        acc = [D.fit_description(net, NUMS[h], list(range(8)), 300, rate=2.0, start=mean_e)[3] for h in ho]
        sc = [D.scratch(NUMS[h], list(range(8)), 300, hidden=16, seed=seed * 100 + h, rate=2.0)[2] for h in ho]
        row[f"n{n}"] = dict(train_mastered=float(D.mastered(net, tr, NUMS).mean()), new=float(np.mean(acc)), scratch=float(np.mean(sc)))
    return row


PRED = {"all": [{"measure": "new", "arm": "n36", "is": ">=", "value": 0.9, "stat": "mean"}]}
TEXT = ("Adding training tasks does not make a held-out task's description findable: even with 36 of the 40 tasks as training tasks, the description "
        "found from all 8 questions of a held-out task gives right answers on at least 90% of its 8 questions on average. I expect this to be refuted; "
        "l011 reached 0.74 with 32 training tasks.")


def results(rows):
    return {"arms": {f"n{n}": dict(new=[r[f"n{n}"]["new"] for r in rows], train_mastered=[r[f"n{n}"]["train_mastered"] for r in rows],
                                   scratch=[r[f"n{n}"]["scratch"] for r in rows]) for n in SIZES}}


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "register":
        protocol.register(dict(
            id=EXPERIMENT_ID, agent="language", question="Do more training tasks make the description of a new task findable?",
            hypothesis=TEXT, prediction=PRED, arms={f"n{n}": f"{n} training tasks" for n in SIZES},
            tasks=["40 three-input functions, 4 held out per seed"], representation="signed@0.1", seeds=SEEDS,
            budget={"train_steps": 3000, "fit_steps": 300}, command="taskset -c 14 .venv/bin/python growing_networks/work/language/l012_description_scale.py run",
            script="growing_networks/work/language/l012_description_scale.py",
            components=protocol.component_versions(["task ladder", "representation", "experiment protocol", "verdict calculator"]),
            follows=["l011-new-task-description-from-examples"]))
    elif cmd == "run":
        done = {json.loads(l)["seed"] for l in OUT.read_text().splitlines() if l.strip()} if OUT.exists() else set()
        with open(OUT, "a") as f:
            for s in SEEDS:
                if s not in done:
                    f.write(json.dumps(one(s)) + "\n"); f.flush()
    elif cmd == "report":
        rows = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]
        for n in SIZES:
            print(f"{n:>3} training tasks: trained tasks mastered {np.mean([r[f'n{n}']['train_mastered'] for r in rows]):.3f}  new task right-answer share {np.mean([r[f'n{n}']['new'] for r in rows]):.3f}  fresh network {np.mean([r[f'n{n}']['scratch'] for r in rows]):.3f}")
        j = protocol.judge(PRED, results(rows)); print("verdict:", j["verdict"], json.dumps(j))
        if len(sys.argv) > 2 and sys.argv[2] == "record":
            protocol.report(EXPERIMENT_ID, results(rows), notes="Detail: growing_networks/work/language/l012_runs.jsonl")
