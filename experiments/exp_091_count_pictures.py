"""exp-091: counting lines, dots and mixed shapes from pictures, in the task ladder's thermometer number code.

    python experiments/exp_091_count_pictures.py register
    python experiments/exp_091_count_pictures.py run --out DIR --seeds 9101 [--quick]
"""
import argparse, json, sys, time
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import DECISION_CRITERIA, Store, register_once  # noqa: E402

EXPERIMENT_ID = "exp-091-count-pictures"

HYPOTHESIS = f"""\
CONTEXT: The project owner asked for seeing to be joined to number early ("a single line for 1, two lines for 2, three for
three"). Pictures here are 24 by 24 pixels with three colour planes: 1 to 7 objects at random places, no two touching,
on a grey background (0.2 to 0.8) lighter or darker by 0.25 to 0.7, each object with its own brightness factor (0.7 to 1),
one of four hues (grey, red, green, blue), noise up to 0.08. Lines are 1 pixel thick and 5 to 14 long, all in one picture
horizontal or all vertical; dots are 3 by 3; squares are 4 by 4; mixed pictures draw each object from line, dot and square
(shorter lines). The answer is the count in the task ladder's number code (thermometer: 7 nodes, node k is on when the
count is at least k); the answer read is the number of nodes above zero. The reader is a private convolutional body
(four 3 by 3 layers, field of view 9 pixels, summed over the picture) with a small head; it is not the shared network 0.3.

HYPOTHESIS: counting is learnable from pictures, takes thousands of pictures (not tens), and does not extend to counts
or shapes never seen in training, because the number code of a count never shown has no training signal.

PREDICTION (exact count right, unseen pictures, 1,000 to 2,000 per test, 2 to 3 runs; steps 1,200 up to 1,000 pictures, 2,000
from 3,000): (1) lines: under 50% exact at 100 pictures, at least 90% at 3,000 pictures, at least 97% at 10,000
pictures (99% is not predicted to be reached). (2) with count 6 held back (trained on 1 to 5 and 7, 3,000 pictures), exact
accuracy on count 6 is under 50% (the commonest-answer baseline is under 20%; copying the nearest trained count gives
0%). (3) with counts 6 and 7 held back, exact accuracy on them is under 10% (the thermometer nodes 6 and 7 never
saw a 'yes'). (4) a lines-only reader is under 50% exact on dots. (5) a reader trained on lines and dots is under 70% on
squares it never saw. REFUTED if (1) at 3,000 pictures is under 70% or (4) is over 85%.

{DECISION_CRITERIA}"""


def register():
    register_once(Store("store"), experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
                  changes="new: counting pictures, counting reader (perception/counting.py)",
                  conditions={"task_ref": "connect4@v2", "benchmark_ref": "connect4-benchmark@v1", "config": {},
                              "seed": 9101},
                  prior_art=["exp-078-digits"], tags=["swarm-perception", "round-6"])


STEPS = lambda n: 1200 if n <= 1000 else 2000


def run(out, seeds, quick):
    ex = Store("store").experiments.get(EXPERIMENT_ID)
    if ex is None or ex.hypothesis.strip() != HYPOTHESIS.strip():
        raise SystemExit("not registered with this exact text")
    import torch
    from perception.counting import make_set, therm, CountReader, fit, count_loss, predict, decode
    out.mkdir(parents=True, exist_ok=True)
    resfile = out / "exp091.jsonl"
    ALL = ("line", "dot", "square")

    def log(rec):
        print(json.dumps(rec), flush=True)
        with resfile.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    def evaluate(net, seed, shapes, counts=range(1, 8)):
        X, c, _ = make_set(1500, np.random.default_rng(seed + 31), counts=counts, shapes=shapes)
        pred = decode(predict(net, X)).numpy()
        return X, c, pred

    def train(seed, n, shapes, counts, steps=None):
        X, c, _ = make_set(n, np.random.default_rng(seed * 7 + n), counts=counts, shapes=shapes)
        torch.manual_seed(seed)
        net = CountReader()
        t = time.time()
        fit(net, X, therm(c), steps or STEPS(n), seed, count_loss, lr=3e-3)
        return net, c, time.time() - t

    def report(seed, tag, net, train_counts, train_c, tests, extra=None):
        common = int(np.bincount(train_c).argmax())
        for name, shapes, counts in tests:
            X, c, pred = evaluate(net, seed, shapes, counts)
            tc = np.array(sorted(set(train_counts)))
            nearest = tc[np.abs(c[:, None] - tc[None]).argmin(1)]
            rec = dict(seed=seed, arm=tag, test=name, exact=float((pred == c).mean()), within1=float((np.abs(pred - c) <= 1).mean()),
                       commonest_baseline=float((c == common).mean()), nearest_trained_baseline=float((c == nearest).mean()),
                       per_count=[float((pred[c == k] == k).mean()) if (c == k).any() else None for k in range(1, 8)])
            if extra:
                rec.update(extra)
            log(rec)

    base = list(range(1, 8))
    for seed in seeds:
        first = seed in (9101, 9102)
        sizes = [100, 300, 1000, 3000] + ([10000] if first else [])
        for n in sizes:
            net, c, ts = train(seed, n, ("line",), base)
            report(seed, f"lines n={n}", net, base, c, [("lines", ("line",), base)], dict(size=n, train_s=ts))
            if n == 3000:
                report(seed, "lines n=3000", net, base, c, [("dots (never trained)", ("dot",), base),
                                                          ("mixed (never trained)", ALL, base)], dict(size=n))
        if quick:
            continue
        for shp, nm in ((("dot",), "dots"), (ALL, "mixed")):
            for n in ((3000,) if not first else (1000, 3000)):
                net, c, ts = train(seed, n, shp, base)
                report(seed, f"{nm} n={n}", net, base, c, [(nm, shp, base)], dict(size=n, train_s=ts))
        # counts held back
        tc = [1, 2, 3, 4, 5, 7]
        net, c, ts = train(seed, 3000, ("line",), tc)
        report(seed, "lines, count 6 held back", net, tc, c, [("count 6 only", ("line",), [6]), ("trained counts", ("line",), tc)])
        tc = [1, 2, 3, 4, 5]
        net, c, ts = train(seed, 3000, ("line",), tc)
        report(seed, "lines, counts 6 and 7 held back", net, tc, c, [("counts 6 and 7 only", ("line",), [6, 7]), ("trained counts", ("line",), tc)])
        # shapes held back
        net, c, ts = train(seed, 3000, ("line", "dot"), base)
        report(seed, "lines and dots, squares held back", net, base, c, [("squares", ("square",), base), ("lines and dots", ("line", "dot"), base),
                                                                          ("mixed incl. squares", ALL, base)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    r = sub.add_parser("run"); r.add_argument("--out", type=Path, required=True)
    r.add_argument("--seeds", default="9101"); r.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.cmd == "register":
        register()
    else:
        run(a.out, [int(x) for x in a.seeds.split(",")], a.quick)
