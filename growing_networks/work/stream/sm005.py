"""sm005: can a growth rule find the memory? Start with 2 hidden neurons and no delayed connection; grow when stalled (see grow8.py).
Task: the last symbol of all 235 sentences (five kinds), as in sm001.
Run: taskset -c 4 .venv/bin/python growing_networks/work/stream/sm005.py [--dry] [--seeds ...]"""
import sys, json, argparse
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sl8 import *
import grow8
import reg8

ID = "sm005-growth-finds-memory"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(8500, 8510)))
args = ap.parse_args()
MODES = ["scored", "random", "ordinary"]
pred = {"all": [
    {"measure": "mastered", "arm": "scored", "is": ">=", "value": 0.8, "stat": "mean"},
    {"measure": "mastered", "arm": "ordinary", "is": "<=", "value": 0.1, "stat": "mean"},
    {"measure": "share_delayed", "arm": "scored", "is": ">=", "value": 0.6, "stat": "mean"},
    {"measure": "acc_no_delays", "arm": "scored", "is": "<=", "value": 0.5, "stat": "mean"},
    {"measure": "compute", "arm": "scored", "is": "<", "than_arm": "random", "times": 1.0},
]}
reg8.register(ID, "Starting with no delayed connection, does a rule that adds a part when learning stalls, scored on loss fall per unit of work, add delayed connections where they are needed, and reach the last symbol of every sentence?",
    "Without memory the loss stalls at the level of guessing from the current symbol; every new ordinary neuron (reading only the current symbol) fails to help, so the scored rule should pick delayed connections (cheaper per unit of work and the only ones that lower the loss) and master the task; picking at random wastes work on useless parts; removing all delayed links from the grown network should destroy its answers.",
    pred, {"scored": "stall -> try 2 neurons, 4 hidden links, 4 input links for 15 steps each on a copy, keep the best by loss fall per added multiply-add",
           "random": "stall -> add one random candidate from the same pool, no probing", "ordinary": "stall -> scored, but only new neurons are allowed"},
    ["less", "add", "sub", "next", "max"], args.seeds,
    {"compute_cap": 6e9, "lr": 0.03, "block": 25, "probe_steps": 15, "max_hidden": 24, "lags": 4, "stall": "loss fell by under 3% over the last 2 blocks of 25 steps, 3 blocks since the last addition",
     "compute_counts_probes": True},
    "taskset -c 4 .venv/bin/python growing_networks/work/stream/sm005.py", "growing_networks/work/stream/sm005.py", dry=args.dry, follows=["sm001-smallest-memory"])
rows = all_rows(KINDS)
cls = classes_of(rows, last_only=True)
res = {"arms": {m: {k: [] for k in ("mastered", "steps", "compute", "hidden", "input_links", "hidden_links", "events", "share_delayed", "first_is_delay",
                                    "acc_final", "acc_no_delays", "acc_no_hidden_links", "acc_no_input_links", "max_lag")} for m in MODES}, "event_logs": {m: [] for m in MODES}}
for seed in args.seeds:
    for m in MODES:
        r = grow8.run(rows, np.random.default_rng(seed), cls, m)
        net = r["net"]
        d = res["arms"][m]
        ev = r["events"]
        d["mastered"].append(int(r["mastered"])); d["steps"].append(r["steps"]); d["compute"].append(r["compute"] if r["mastered"] else None)
        d["hidden"].append(r["hidden"]); d["input_links"].append(r["input_links"]); d["hidden_links"].append(r["hidden_links"]); d["events"].append(len(ev))
        d["share_delayed"].append(float(np.mean([e[1] != "neuron" for e in ev])) if ev else 0.0)
        d["first_is_delay"].append(int(bool(ev) and ev[0][1] != "neuron"))
        d["acc_final"].append(net.acc_last(rows))
        Mj, Mh = net.Mj.copy(), net.Mh.copy()
        net.Mj[:] = 0; net.Mh[:] = 0; d["acc_no_delays"].append(net.acc_last(rows))
        net.Mj[:] = Mj; d["acc_no_hidden_links"].append(net.acc_last(rows))
        net.Mj[:] = 0; net.Mh[:] = Mh; d["acc_no_input_links"].append(net.acc_last(rows))
        d["max_lag"].append(max(r["lags"]) if r["lags"] else 0)
        res["event_logs"][m].append([[int(e[0]), e[1]] + ([int(e[2])] if e[2] is not None else []) for e in ev])
    print("seed", seed, {m: (res["arms"][m]["mastered"][-1], res["arms"][m]["hidden"][-1], res["arms"][m]["input_links"][-1], res["arms"][m]["hidden_links"][-1]) for m in MODES}, flush=True)
for m, d in res["arms"].items():
    ok = [c for c in d["compute"] if c is not None]
    print(f"{m:9s} mastered {np.mean(d['mastered']):.2f} median compute {np.median(ok) if ok else None} hidden {np.mean(d['hidden']):.1f} input links {np.mean(d['input_links']):.1f} hidden links {np.mean(d['hidden_links']):.1f} share delayed {np.mean(d['share_delayed']):.2f} acc no delays {np.mean(d['acc_no_delays']):.2f}")
print(reg8.report(ID, res, "Compute includes the probes. 'Delayed links' = delayed input links (one per lag and neuron, 4 weights each) and hidden links (one weight each). acc_no_delays: accuracy on the 235 sentences when all delayed links are switched off after growth, without retraining.", dry=args.dry))
json.dump(res, open(__file__.replace(".py", "_dry_results.json" if args.dry else "_results.json"), "w"))
