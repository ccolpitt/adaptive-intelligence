"""st006: held-back sums. Train on 24 of the 36 sums a+b (digits 0..5), test on the other 12.
Run: taskset -c 2 .venv/bin/python growing_networks/work/streams/st006.py [--dry] [--seeds ...]"""
import sys, json, argparse
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from heldout import *
import reg

ID = "st006-held-back-sums"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(6000, 6010)))
args = ap.parse_args()
ARMS = {"numbers": "number code, smallest network that masters the 24 trained sums",
        "onehot": "symbols at fixed positions, one-hot, same size",
        "emb": "one shared learned vector per digit (3 numbers), same size, 3000 steps, weight decay 0.01",
        "sym_after_real": "the number network, then symbols with all weights open (new symbol input weights)",
        "sym_after_shuffled": "control: first phase on shuffled answers, same size and steps",
        "symrows_after_real": "the number network frozen; only the symbol input weights (the digits' vectors) are learned",
        "symrows_after_shuffled": "control for the frozen version",
        "baseline_common": "always the commonest trained answer",
        "baseline_nearest": "the answer of the nearest trained question (city-block distance between digit pairs)",
        "baseline_swapped": "the answer of the swapped pair if trained, else the nearest"}
pred = {"all": [
    {"measure": "test", "arm": "numbers", "is": ">=", "value": 0.8},
    {"measure": "test", "arm": "onehot", "is": "<=", "value": 0.25},
    {"measure": "test", "arm": "emb", "is": "<=", "value": 0.25},
    {"measure": "test", "arm": "symrows_after_real", "is": ">=", "value": 0.4},
    {"measure": "test", "arm": "symrows_after_real", "is": ">", "than_arm": "symrows_after_shuffled", "times": 2.0},
    {"measure": "test", "arm": "symrows_after_real", "is": ">", "than_arm": "baseline_common", "times": 3.0},
    {"measure": "test", "arm": "symrows_after_real", "is": "<", "than_arm": "baseline_swapped", "times": 1.0},
]}
reg.register(ID, "Trained on some sums and tested on others, how accurate are symbols (one-hot, embedding, learned against a number-built network) beside numbers and the two baselines (commonest answer, nearest trained question)?",
    "Held-back sums can only be answered by a network that holds the sum as a quantity. Symbols with no tie to numbers should stay near chance. If the digits' vectors can be learned against a network built from numbers, they should carry enough of the number's meaning to answer some held-back sums, beyond a shuffled-answer control.",
    pred, ARMS, ["add, digits 0..5, 24 trained and 12 held back"], args.seeds,
    {"max_steps": 4000, "hidden": "smallest that masters the trained sums from numbers"},
    "taskset -c 2 .venv/bin/python growing_networks/work/streams/st006.py", "growing_networks/work/streams/st006.py",
    "number code / one-hot symbols / embedding (see sl.py, emb.py, heldout.py)", dry=args.dry)
res = {"arms": {a: {"test": [], "train": []} for a in ARMS}}
res["arms"]["numbers"]["hidden"] = []
for seed in args.seeds:
    r = run_seed(seed)
    if r is None:
        continue
    for a in ARMS:
        if a.startswith("baseline_"):
            res["arms"][a]["test"].append(r["baselines"][a[len("baseline_"):] if a != "baseline_swapped" else "swapped_else_nearest"])
            res["arms"][a]["train"].append(1.0)
        else:
            res["arms"][a]["test"].append(r[a]["test"])
            res["arms"][a]["train"].append(r[a]["train"])
    res["arms"]["numbers"]["hidden"].append(r["h"])
for a in ARMS:
    print(f"{a:24s} test {np.mean(res['arms'][a]['test']):.2f} (min {np.min(res['arms'][a]['test']):.2f} max {np.max(res['arms'][a]['test']):.2f})  train {np.mean(res['arms'][a]['train']):.2f}")
print("hidden", res["arms"]["numbers"]["hidden"])
out = reg.report(ID, res, "Seeds 6000-6009, a different random split per seed (12 held-back questions each, 120 in all). test = share of the held-back sums answered right. Chance among 11 answer symbols is about 0.09.", dry=args.dry)
print(out)
json.dump(res, open(__file__.replace(".py", "_results.json"), "w"))
