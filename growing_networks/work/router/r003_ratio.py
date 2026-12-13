"""r003: the milestone ratio on 10 seeds not used for tuning (100..109).
Shared side: the closing method and size chosen on tuning seeds in r002. Separate side: per task, the activation and learning rate that
won most often on tuning seeds in r001; the smallest size in the same grid, 3 restarts, every try charged."""
import sys, json, time
from collections import Counter
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
import rlib
from rnet import method
from tasks2 import make_tasks2
from swarm import protocol

EID = "r003-milestone-ratio"
METHOD, H = sys.argv[1], int(sys.argv[2])
SEEDS = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 and not sys.argv[3].startswith("-") else list(range(100, 110))
SIZES = (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 24)


def tuned_combos():
    rows = json.load(open(HERE / "r001_rows.json"))
    K = len(rows[0]["act"])
    return [Counter((r["act"][t], r["lr"][t]) for r in rows).most_common(1)[0][0] for t in range(K)]


def separate_tuned(Y, seed, combos):
    K = Y.shape[0]
    hidden = np.zeros(K, dtype=int); final = np.zeros(K); search = np.zeros(K); kept = np.zeros(K, dtype=bool)
    for cb in set(combos):
        idx = [t for t in range(K) if combos[t] == cb]
        r = rlib.separate_search(Y[idx], seed, sizes=SIZES, acts=(cb[0],), lrs=(cb[1],), restarts=3, max_steps=3000)
        hidden[idx] = r["hidden"]; final[idx] = r["final"]; search[idx] = r["search"]; kept[idx] = r["kept"]
    return hidden, final, search, kept


def main():
    dry = "--dry" in sys.argv
    arm = f"{METHOD}_{H}"
    pred = {"all": [
        {"measure": "kept", "arm": arm, "is": ">=", "value": 24, "stat": "min"},
        {"measure": "ratio_per_question", "arm": arm, "is": "<", "value": 1.0},
        {"measure": "ratio_train_final", "arm": arm, "is": "<", "value": 1.0},
        {"measure": "ratio_train_with_search", "arm": arm, "is": "<", "value": 1.0}]}
    if not dry:
        protocol.register(dict(id=EID, agent="router",
            question="With both sides tuned on other seeds, does the shared network with closed gates do fewer multiplications per question, and in training, than 24 separate networks?",
            hypothesis="Stated as the milestone (all four parts below 1 / all kept), so that the verdict says plainly whether it is reached. From the tuning runs I expect the per-question part to fail (about 1.4 to 1.8 times) and the with-search training part to hold.",
            prediction=pred,
            arms={arm: f"shared network, {H} hidden, gates closed by {METHOD} (r002)", "separate": "one network per task, tuned activation and rate from r001, smallest size, 3 restarts"},
            tasks=["prod_mod*", "sum_mod*", "par_*"], representation="8 input bits +-1", seeds=SEEDS, budget={"shared_max_steps": 6000, "separate_max_steps": 3000},
            command=f"taskset -c 2 .venv/bin/python growing_networks/work/router/r003_ratio.py {METHOD} {H}", script="growing_networks/work/router/r003_ratio.py",
            follows=["r001-separate-larger-tasks", "r002-gates-that-close"], components=protocol.component_versions([])))
    T = make_tasks2()
    combos = tuned_combos()
    keys = ["kept", "open_mean", "per_question", "sep_per_question", "sep_mean_hidden", "ratio_per_question", "ratio_train_final", "ratio_train_with_search", "ov_same", "ov_diff"]
    res = {"arms": {arm: {k: [] for k in keys}}}
    rows = []
    for s in SEEDS:
        t0 = time.time()
        net, r = method(METHOD, T["Y"], T["skill"], H, 9000 + s)
        hid, fin, sea, kp = separate_tuned(T["Y"], s, combos)
        sep_pq = float(np.mean(hid * rlib.PER_NEURON + 1))
        d = dict(kept=r["kept"], open_mean=r["open_mean"], per_question=r["per_question"], sep_per_question=sep_pq, sep_mean_hidden=float(hid.mean()),
                 ratio_per_question=r["per_question"] / sep_pq, ratio_train_final=r["train_compute"] / fin.sum(),
                 ratio_train_with_search=r["train_compute"] / sea.sum(), ov_same=r["ov_same"], ov_diff=r["ov_diff"])
        for k in keys:
            res["arms"][arm][k].append(d[k])
        rows.append(dict(seed=s, sep_kept=int(kp.sum()), sep_hidden=hid.tolist(), shared_train=r["train_compute"], sep_final=float(fin.sum()), sep_search=float(sea.sum()),
                         secs=time.time() - t0, **d))
        print(s, json.dumps({k: round(v, 3) for k, v in d.items()}), flush=True)
        json.dump(rows, open(HERE / f"r003_rows_{arm}.json", "w"))
    for k in ("ratio_per_question", "ratio_train_final", "ratio_train_with_search"):
        v = res["arms"][arm][k]
        print(k, "median %.3f" % np.median(v), "runs below 1:", sum(x < 1 for x in v), "of", len(v))
    j = protocol.judge(pred, res)
    print(j["verdict"], json.dumps(j["parts"]))
    if not dry:
        protocol.report(EID, res, notes=f"Rows in growing_networks/work/router/r003_rows_{arm}.json.")


main()
