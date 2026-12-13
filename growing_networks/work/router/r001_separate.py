"""r001: what do separate networks cost on the larger task set? Also tunes the separate side (activation, learning rate) on seeds 0..2."""
import sys, json, time
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
from rlib import *
from tasks2 import make_tasks2
from swarm import protocol

EID = "r001-separate-larger-tasks"
SEEDS = [0, 1, 2]
SIZES = (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 24)


def main():
    pred = {"all": [
        {"measure": "kept", "arm": "separate", "is": ">=", "value": 24, "stat": "min"},
        {"measure": "median_hidden", "arm": "separate", "is": ">=", "value": 6, "stat": "median"},
        {"measure": "tasks_with_8_or_more", "arm": "separate", "is": ">=", "value": 8, "stat": "median"}]}
    dry = "--dry" in sys.argv
    if not dry:
        protocol.register(dict(id=EID, agent="router",
            question="On three skills of eight tasks each (product residues, sum residues, parity of 6 or 7 bits), on 8 input bits, how many hidden neurons does one separate network need per task, and what does it cost?",
            hypothesis="These tasks, unlike the six-input ones of round six, need several hidden neurons each (median at least 6, at least 8 of 24 needing 8 or more), so a shared network has something to save.",
            prediction=pred,
            arms={"separate": "one network per task, one hidden layer, no direct path; smallest size in a grid, best of tanh/ReLU and learning rate 0.03/0.1, three restarts, every try charged"},
            tasks=["prod_mod*", "sum_mod*", "par_*"], representation="8 input bits as +1/-1, answer sign, all 256 questions", seeds=SEEDS,
            budget={"max_steps": 3000, "restarts": 3, "sizes": list(SIZES)},
            command="taskset -c 2 .venv/bin/python growing_networks/work/router/r001_separate.py",
            script="growing_networks/work/router/r001_separate.py", components=protocol.component_versions([])))
    T = make_tasks2()
    keys = ["kept", "median_hidden", "tasks_with_8_or_more", "mean_hidden", "per_question", "final_compute", "search_compute", "frac_tanh", "frac_lr01"]
    res = {"arms": {"separate": {k: [] for k in keys}}}
    rows = []
    for s in SEEDS:
        t0 = time.time()
        r = separate_search(T["Y"], s, sizes=SIZES, restarts=3, max_steps=3000)
        d = res["arms"]["separate"]
        d["kept"].append(int(r["kept"].sum())); d["median_hidden"].append(float(np.median(r["hidden"])))
        d["tasks_with_8_or_more"].append(int((r["hidden"] >= 8).sum())); d["mean_hidden"].append(float(r["hidden"].mean()))
        d["per_question"].append(separate_per_question(r["hidden"])); d["final_compute"].append(float(r["final"].sum()))
        d["search_compute"].append(float(r["search"].sum()))
        d["frac_tanh"].append(float(np.mean([a == "tanh" for a in r["act"]]))); d["frac_lr01"].append(float(np.mean([l == 0.1 for l in r["lr"]])))
        rows.append(dict(seed=s, hidden=r["hidden"].tolist(), act=r["act"], lr=r["lr"], final=r["final"].tolist(), search=r["search"].tolist(), secs=time.time() - t0))
        print(s, rows[-1]["secs"], r["hidden"].tolist(), flush=True)
    json.dump(rows, open(HERE / "r001_rows.json", "w"))
    print(json.dumps(res["arms"]["separate"]))
    j = protocol.judge(pred, res)
    print(j["verdict"])
    if not dry:
        protocol.report(EID, res, notes="Separate-network baseline on the round-seven task set; per-task sizes in growing_networks/work/router/r001_rows.json.")


main()
