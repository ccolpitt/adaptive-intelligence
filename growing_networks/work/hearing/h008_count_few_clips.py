"""h008: how few clips does counting beeps need? (h002 showed 98.8% at 300 clips.) Also seen against the same count with 'scratch' MLP on flat features.
   Run: cd growing_networks/work/hearing, then taskset -c 5 ../../../.venv/bin/python h008_count_few_clips.py"""
import numpy as np, time
from common import *
from sounds import *

EID = "h008-count-few-clips"
SIZES = [20, 50, 100, 200, 300]
STEPS = 1500


def main():
    args = cli([11001, 11002, 11003, 11004])
    pred = {"all": [
        {"measure": "exact_100", "arm": "local_conv_sum", "is": ">=", "value": 0.9},
        {"measure": "exact_300", "arm": "local_conv_sum", "is": ">=", "value": 0.97},
        {"measure": "exact_100", "arm": "flat_mlp", "is": "<", "than_arm": "local_conv_sum", "times": 1.0}]}
    register(args, dict(id=EID, question="How few training clips does counting 1 to 7 beeps need, and does the counting body (sum over time of local patterns) matter against a plain network on the flattened features?",
        hypothesis="The local counting body counts onsets and so needs few clips: at least 90% exact on all counts from 100 clips and 97% from 300. A plain 32-neuron network on the flattened 48 by 24 features, which has no notion of 'one more beep', is worse at every size.",
        prediction=pred, arms={"local_conv_sum": "three kernel-3 convolutions along time, sum over time, 64-ReLU head, one number (as h002)", "flat_mlp": "flatten, 64 ReLU, one number"},
        tasks=["count_beeps"], seeds=args.seeds, budget={"steps": STEPS, "sizes": SIZES, "test_clips": 2100},
        command="cd growing_networks/work/hearing && taskset -c 5 ../../../.venv/bin/python h008_count_few_clips.py"), "h008_count_few_clips.py")
    R = {"arms": {a: {f"exact_{n}": [] for n in SIZES} for a in ("local_conv_sum", "flat_mlp")}}
    t0 = time.time()
    for seed in args.seeds:
        rng = np.random.default_rng(seed * 31 + 2)
        Xte, cte = count_data(2100, rng)
        for n in SIZES:
            Xtr, ctr = count_data(n, rng)
            for arm in R["arms"]:
                setup(seed)
                net = Reader(1) if arm == "local_conv_sum" else MLP(hidden=64)
                fit(net, Xtr, ctr.astype(np.float32), STEPS, seed, mse1)
                p = np.clip(np.rint(predict(net, Xte).squeeze(-1).numpy()), 0, 9)
                R["arms"][arm][f"exact_{n}"].append(float((p == cte).mean()))
        print(seed, {a: [round(R["arms"][a][f"exact_{n}"][-1], 3) for n in SIZES] for a in R["arms"]}, round(time.time() - t0), flush=True)
    R["sizes"] = SIZES
    finish(args, EID, R, "exact_N = share of 2100 fresh clips (300 per count, 1-7) with exactly the right count after training on N clips; commonest-count baseline is about 1/7; 4 runs (11001-11004)")


main()
