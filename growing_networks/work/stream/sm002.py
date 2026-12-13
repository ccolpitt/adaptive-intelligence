"""sm002: predict every next symbol, not only the last. Per position: loss against the best possible, accuracy on determined positions.
Four memory designs, all-positions loss, trained on all 235 sentences for a fixed number of steps (3000) with no early stop; the step
at which every determined position was first right is recorded.
Run: taskset -c 4 .venv/bin/python growing_networks/work/stream/sm002.py [--dry] [--seeds ...]"""
import sys, json, argparse
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sl8 import *
import reg8

ID = "sm002-predict-every-symbol"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(8200, 8210)))
args = ap.parse_args()
STEPS = 3000
ARMS = {"win3": (None, 3, 24, 0.06), "win4": (None, 4, 24, 0.06), "full": ("full", 0, 24, 0.06), "own": ("own", 0, 64, 0.06)}
pred = {"all": [
    {"measure": "determined_mastered", "arm": "win4", "is": ">=", "value": 0.9, "stat": "mean"},
    {"measure": "determined_mastered", "arm": "full", "is": ">=", "value": 0.9, "stat": "mean"},
    {"measure": "gap_free", "arm": "win4", "is": "<=", "value": 0.1, "stat": "mean"},
    {"measure": "gap_free", "arm": "full", "is": "<=", "value": 0.1, "stat": "mean"},
    {"measure": "compute_at_mastery", "arm": "win4", "is": "<", "than_arm": "full", "times": 1.0},
]}
reg8.register(ID, "When the network must give the next symbol at every step of every sentence (not only the last), does it reach the best possible loss at the positions that cannot be predicted exactly, and get the determined positions right?",
    "Positions after the first symbol, after the operator and after the first digit of a two-digit sentence depend on the sentence kind, not on arithmetic; the best possible loss there is the entropy of the next symbol given the prefix, averaged over the training sentences. A network that reads the whole prefix (a window of 5 symbols, or recurrent) can reach it. gap_free is the summed difference (nats) between mean loss and the best possible loss over the free positions, measured after 3000 steps.",
    pred, {k: f"recurrent={v[0]}, delayed input lags={v[1]}, hidden={v[2]}, lr={v[3]}" for k, v in ARMS.items()},
    ["less", "add", "sub", "next", "max"], args.seeds,
    {"steps": STEPS, "embedding_dim": 4, "settings": "cheapest that mastered determined positions on 3 of 3 tuning seeds 9100-9102"},
    "taskset -c 4 .venv/bin/python growing_networks/work/stream/sm002.py", "growing_networks/work/stream/sm002.py", dry=args.dry, follows=["sm001-smallest-memory"])
rows = all_rows(KINDS)
cls = classes_of(rows)
ent, det, cnt = entropy_table(rows)
print("best possible loss by position", ent.round(3).tolist(), "sentences reaching it", cnt.tolist())
free_pos = [t for t in range(len(ent)) if ent[t] > 1e-9]
res = {"arms": {a: {"determined_mastered": [], "steps_to_mastery": [], "compute_at_mastery": [], "hidden": [], "gap_free": [], "det_acc": [],
                    **{f"loss_pos{t}": [] for t in range(len(ent))}} for a in ARMS}, "best_loss_by_position": ent.tolist(), "determined_share_by_position": det.sum(0).tolist(), "reaching_position": cnt.tolist()}
for seed in args.seeds:
    for a, (rec, win, h, lr) in ARMS.items():
        net = Net(h, 4, np.random.default_rng(seed), cls, K=4, rec=rec, win=win)
        net.done_compute = None
        s = net.train(rows, STEPS, lr, stop="det", keep_going=True)
        lp, _ = net.loss_by_position(rows)
        cm = net.correct_matrix(rows)
        d = res["arms"][a]
        d["determined_mastered"].append(int(s is not None)); d["steps_to_mastery"].append(s)
        d["compute_at_mastery"].append(net.done_compute if s is not None else None)
        d["hidden"].append(h)
        d["gap_free"].append(float(sum(lp[t] - ent[t] for t in free_pos)))
        d["det_acc"].append(float(cm[det].mean()))
        for t in range(len(ent)):
            d[f"loss_pos{t}"].append(float(lp[t]))
    print("seed", seed, {a: (res["arms"][a]["steps_to_mastery"][-1], round(res["arms"][a]["gap_free"][-1], 3)) for a in ARMS}, flush=True)
for a, d in res["arms"].items():
    ok = [c for c in d["compute_at_mastery"] if c is not None]
    print(f"{a:5s} det-mastered {np.mean(d['determined_mastered']):.2f} median steps {np.median([x for x in d['steps_to_mastery'] if x is not None]) if ok else None} median compute {np.median(ok) if ok else None} gap_free mean {np.mean(d['gap_free']):.3f} det acc {np.mean(d['det_acc']):.3f}")
print(reg8.report(ID, res, "Best possible loss and determined positions are computed from the 235 training sentences taken as equally likely (entropy_table in sl8.py). Position t = loss on symbol t+1 given symbols 0..t (position 0 follows the start symbol). Compute counts all positions.", dry=args.dry))
json.dump(res, open(__file__.replace(".py", "_dry_results.json" if args.dry else "_results.json"), "w"))
