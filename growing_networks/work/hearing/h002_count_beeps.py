"""h002: counting beeps (1 to 7) as one number, count 6 held back, beside the two baselines of ROUND6; clips needed.
   cd growing_networks/work/hearing && taskset -c 5 ../../../.venv/bin/python h002_count_beeps.py"""
import numpy as np, time
from common import *
from sounds import *

EID = "h002-count-beeps"
STEPS = 1500


def run_arm(kind, Xtr, ctr, Xte, cte, seed):
    setup(seed)
    if kind == "one":
        net = Reader(1)
        fit(net, Xtr, ctr.astype(np.float32), STEPS, seed, mse1)
        o = predict(net, Xte).squeeze(-1).numpy(); pred = np.clip(np.rint(o), 0, 9)
    else:
        net = Reader(7)
        fit(net, Xtr, therm(ctr), STEPS, seed, lambda o, y: F.binary_cross_entropy_with_logits(o, y))
        pred = (predict(net, Xte).numpy() > 0).sum(1)
    return pred


def main():
    args = cli([6001, 6002, 6003, 6004])
    pred = {"all": [
        {"measure": "held6_exact", "arm": "one_number", "is": ">=", "value": 0.5},
        {"measure": "held6_exact", "arm": "seven_outputs", "is": "<=", "value": 0.1},
        {"measure": "trained_exact", "arm": "one_number", "is": ">=", "value": 0.9},
        {"measure": "trained_exact", "arm": "seven_outputs", "is": ">=", "value": 0.9},
        {"measure": "all_exact_300", "arm": "one_number", "is": ">=", "value": 0.8},
        {"measure": "all_exact_1000", "arm": "one_number", "is": ">=", "value": 0.95}]}
    register(args, dict(id=EID, question="Can a small network count 1 to 7 beeps of varied pitch and time from band-energy features, answering with one number, and name a count never shown in training? How many clips does it need?",
        hypothesis="As with counting lines (finding L3), one number as the answer lets a count never shown be named by order (count 6 held back: at least half right), while seven yes/no outputs give nothing for the held-back count (<=10%). Both reach 90% on trained counts. A local counting body (convolutions along time, sum over time) needs about 300 clips for 80% and 1000 for 95% on all counts.",
        prediction=pred, arms={"one_number": "answer = one output trained by squared error, read as the output rounded", "seven_outputs": "answer = seven outputs, output k on when count >= k, trained by cross-entropy"},
        tasks=["count_beeps"], seeds=args.seeds, budget={"steps": STEPS, "train_clips": 3000, "test_clips": 1500},
        command="cd growing_networks/work/hearing && taskset -c 5 ../../../.venv/bin/python h002_count_beeps.py"), "h002_count_beeps.py")
    R = {"arms": {"one_number": {}, "seven_outputs": {}}, "baselines": {}}
    keys = ["held6_exact", "held6_within1", "trained_exact", "trained_within1", "held6_mean_answer", "baseline_commonest_held6", "baseline_nearest_trained_held6", "held4_exact", "held4_within1"]
    for arm in R["arms"]:
        for k in keys + ["all_exact_300", "all_exact_1000", "all_exact_3000"]:
            R["arms"][arm][k] = []
    t0 = time.time()
    for seed in args.seeds:
        rng = np.random.default_rng(seed * 11 + 3)
        Xte_all, cte_all = count_data(2100, rng)
        for hold in (6, 4):
            tr_counts = [c for c in range(1, 8) if c != hold]
            Xtr, ctr = count_data(3000, rng, tr_counts)
            for arm, kind in (("one_number", "one"), ("seven_outputs", "seven")):
                p = run_arm(kind, Xtr, ctr, Xte_all, cte_all, seed)
                h = cte_all == hold
                A = R["arms"][arm]
                if hold == 6:
                    A["held6_exact"].append(float((p[h] == hold).mean())); A["held6_within1"].append(float((np.abs(p[h] - hold) <= 1).mean()))
                    A["held6_mean_answer"].append(float(p[h].mean()))
                    A["trained_exact"].append(float((p[~h] == cte_all[~h]).mean())); A["trained_within1"].append(float((np.abs(p[~h] - cte_all[~h]) <= 1).mean()))
                    com = np.bincount(ctr).argmax()
                    A["baseline_commonest_held6"].append(float((com == hold)))
                    A["baseline_nearest_trained_held6"].append(0.0)      # no trained count equals 6, so copying a trained count is never right
                else:
                    A["held4_exact"].append(float((p[h] == hold).mean())); A["held4_within1"].append(float((np.abs(p[h] - hold) <= 1).mean()))
        for n in (300, 1000, 3000):
            Xtr, ctr = count_data(n, rng)
            for arm, kind in (("one_number", "one"), ("seven_outputs", "seven")):
                p = run_arm(kind, Xtr, ctr, Xte_all, cte_all, seed)
                R["arms"][arm][f"all_exact_{n}"].append(float((p == cte_all).mean()))
        print(seed, {a: {k: round(v[-1], 3) for k, v in R["arms"][a].items() if v} for a in R["arms"]}, round(time.time() - t0), flush=True)
    finish(args, EID, R, "exact = share of 2100 fresh clips (300 per count, 1-7) with exactly the right count; held6 = clips of count 6 when no training clip had 6; baselines: commonest trained count and copying a trained count are 0 on a held-back count; 4 runs (seeds 6001-6004)")

main()
