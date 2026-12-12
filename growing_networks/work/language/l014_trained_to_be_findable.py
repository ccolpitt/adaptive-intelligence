"""l014: if the shared network is trained so that a description can be FOUND from 4 answered questions (descr_meta.py), are new tasks findable?

Same split as l010 (seeds 0-9: 32 training tasks, 8 held out, from l010's BASE). 1500 outer steps. Held-out task: description found by 5
gradient steps from the shared start vector on m questions (m = 2, 4, 8); measure = share of the 8 answers right. Control: fresh network
without description taught the same m questions for 300 steps (l010's control).

    l014_trained_to_be_findable.py register | run | report [record]
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.work.language import descr as D, descr_meta as M, sched_tasks as T
from swarm import protocol

HERE = Path(__file__).parent
EXPERIMENT_ID = "l014-trained-to-be-findable"
SEEDS = list(range(10))
BASE = 1_000
NUMS = T.POOL
NT = len(NUMS)
MS = [2, 4, 8]
OUT = HERE / "l014_runs.jsonl"
PRED = {"all": [{"measure": "acc", "arm": "m4_trained_findable", "is": ">=", "than_arm": "m4_fresh_network", "times": 1.0, "stat": "mean"}]}
TEXT = ("Training the shared network so that descriptions can be found from 4 questions makes a held-out task's description, found from 4 "
        "questions, give at least as many right answers on all 8 as a fresh network taught the same 4 questions. A 2-seed pilot says no: "
        "0.69 against 0.77, although the training tasks themselves are found well (0.81).")


def one(seed):
    rng = np.random.default_rng(BASE + seed)
    perm = rng.permutation(NT)
    tr, ho = [int(i) for i in perm[:32]], [int(i) for i in perm[32:]]
    net = D.Net(NT, d=4, hidden=16, seed=seed)
    s0 = M.train_meta(net, tr, NUMS, 1500, rate=1.0, inner_steps=5, inner_rate=2.0, m=4, seed=seed, start=np.zeros(4))
    row = dict(seed=seed)
    for m in MS:
        acc, sc, tra = [], [], []
        for h in ho:
            for k in range(3):
                rows = sorted(np.random.default_rng(10_000 * seed + 100 * h + 10 * m + k).choice(8, m, replace=False).tolist())
                acc.append(D.fit_description(net, NUMS[h], rows, 5, rate=2.0, start=s0)[3])
                sc.append(D.scratch(NUMS[h], rows, 300, hidden=16, seed=1000 * seed + h, rate=2.0)[2])
        for h in tr:
            rows = sorted(np.random.default_rng(10_000 * seed + 100 * h + m).choice(8, m, replace=False).tolist())
            tra.append(D.fit_description(net, NUMS[h], rows, 5, rate=2.0, start=s0)[3])
        row[f"m{m}"] = dict(heldout=float(np.mean(acc)), fresh=float(np.mean(sc)), training=float(np.mean(tra)))
    return row


def results(rows):
    arms = {}
    for m in MS:
        arms[f"m{m}_trained_findable"] = dict(acc=[r[f"m{m}"]["heldout"] for r in rows])
        arms[f"m{m}_fresh_network"] = dict(acc=[r[f"m{m}"]["fresh"] for r in rows])
        arms[f"m{m}_training_tasks"] = dict(acc=[r[f"m{m}"]["training"] for r in rows])
    return {"arms": arms}


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "register":
        protocol.register(dict(
            id=EXPERIMENT_ID, agent="language", question="Is a new task findable if the network was trained to make descriptions findable?",
            hypothesis=TEXT, prediction=PRED,
            arms={f"m{m}_{k}": f"{m} answered questions: {k}" for m in MS for k in ("trained_findable", "fresh_network", "training_tasks")},
            tasks=["40 three-input functions, 32 train / 8 held out per seed (as l010)"], representation="signed@0.1", seeds=SEEDS,
            budget={"outer_steps": 1500, "inner_steps": 5}, command="taskset -c 14 .venv/bin/python growing_networks/work/language/l014_trained_to_be_findable.py run",
            script="growing_networks/work/language/l014_trained_to_be_findable.py",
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
        for m in MS:
            print(f"m={m}: new tasks {np.mean([r[f'm{m}']['heldout'] for r in rows]):.3f}  fresh network {np.mean([r[f'm{m}']['fresh'] for r in rows]):.3f}  training tasks {np.mean([r[f'm{m}']['training'] for r in rows]):.3f}")
        j = protocol.judge(PRED, results(rows)); print("verdict:", j["verdict"], json.dumps(j))
        if len(sys.argv) > 2 and sys.argv[2] == "record":
            protocol.report(EXPERIMENT_ID, results(rows), notes="Detail: growing_networks/work/language/l014_runs.jsonl")
