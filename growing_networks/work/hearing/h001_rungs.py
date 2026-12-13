"""h001: first rungs of hearing. Clips needed to reach 99% on unseen clips, for five yes/no tasks.
   cd growing_networks/work/hearing && taskset -c 5 ../../../.venv/bin/python h001_rungs.py"""
import numpy as np, time
from common import *
from sounds import *

EID = "h001-hearing-rungs"
SIZES = [50, 100, 200, 400, 800, 1600]
STEPS = 800


def main():
    args = cli([5001, 5002, 5003, 5004])
    pred = {"all": [{"measure": f"clips_needed:{r}", "arm": "conv", "is": "<=", "value": 1600} for r in RUNGS] +
            [{"measure": "clips_needed:high", "arm": "conv", "is": "<=", "value": 200}]}
    register(args, dict(id=EID, question="How many clips does a small network need to reach 99% on unseen clips for each first hearing rung: sound or silence, loud or soft, high or low, one tone or two, rising or falling?",
        hypothesis="Each rung is learnable from at most 1600 clips by a small convolution over time of band energies; high or low (a position in the bands) is the cheapest, at most 200 clips; loud-vs-soft, two tones and rising need more because they need a comparison across bands or frames. Tasks are made with a gap between the two classes (loud 0.55-1 vs soft 0.1-0.3; high 450-750 Hz vs low 150-350; two tones >=150 Hz apart; glide >=150 Hz), except sound vs silence where a tone of amplitude 0.1 meets noise up to 0.03.",
        prediction=pred, arms={"conv": "three kernel-3 convolutions along time over 24 bands, 16 channels, mean and max over time, a 32-neuron hidden layer, one output, cross-entropy, Adam, 800 steps of 64 clips"},
        tasks=RUNGS, seeds=args.seeds, budget={"steps": STEPS, "train_clips": SIZES, "test_clips": 2000},
        command="cd growing_networks/work/hearing && taskset -c 5 ../../../.venv/bin/python h001_rungs.py"), "h001_rungs.py")
    res = {"arms": {"conv": {}}}
    table = {}
    t0 = time.time()
    for r in RUNGS:
        needed, curves = [], []
        for seed in args.seeds:
            setup(seed); rng = np.random.default_rng(seed * 7 + 1)
            Xt, yt = rung_data(r, 2000, rng); Xt = features(Xt)
            accs = []
            for n in SIZES:
                Xw, y = rung_data(r, n, rng); X = features(Xw)
                net = Reader(1, body=Conv1P(16), hidden=32)
                fit(net, X, y.astype(np.float32), STEPS, seed, bce)
                accs.append(float(((predict(net, Xt).squeeze(-1) > 0).numpy() == yt).mean()))
            curves.append(accs)
            ok = [n for n, a in zip(SIZES, accs) if a >= 0.99]
            needed.append(ok[0] if ok else None)
        res["arms"]["conv"][f"clips_needed:{r}"] = needed
        res["arms"]["conv"][f"acc_by_size:{r}"] = curves
        print(r, needed, np.mean(curves, 0).round(3), round(time.time() - t0), flush=True)
    res["baseline"] = "always the commoner label: about 0.50 on every rung (labels are drawn 50:50)"
    res["sizes"] = SIZES
    finish(args, EID, res, "clips (training clips of one second) needed for >=99% of 2000 unseen clips; None = not reached by 1600; 4 seeds; chance 50%")

main()
