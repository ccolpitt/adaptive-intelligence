"""exp-079: a second look. After the locator's estimate, a refiner looks at a wide crop and corrects the corner
and the cell size (twice), then the board is cut out and read.

    python experiments/exp_079_refine_the_board.py register
    python experiments/exp_079_refine_the_board.py run --out DIR [--sizes 1000,300] [--seeds 2]
"""
import argparse, json, sys, time
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import DECISION_CRITERIA, Store, register_once  # noqa: E402
from exp_075_find_the_board import TESTS, TRAIN, PAIR_CONDITIONS  # noqa: E402

EXPERIMENT_ID = "exp-079-refine-the-board"

HYPOTHESIS = f"""\
CONTEXT: exp-075 finds the board with one look at the whole canvas (a locator) and reads the cells from a crop.
Its corner error grows away from the places it was trained on and for cell sizes outside the trained 6 to 8 pixels
(5 or 9 pixels), and whole boards then fall below 90%.

HYPOTHESIS: a second look fixes this. A refiner (a second locator of the same kind) is shown a crop of the canvas
cut at the first estimate with 2 cells of context on each side, at a fixed 6 pixels per cell, and says where in the
crop the corner and the cell size are; applied twice. At the fixed crop scale the refiner never faces a new cell
size or place, so the errors of the first look are corrected whatever the size.

PREDICTION (1,000 training pictures, 2 runs, 500 held-out positions per condition, whole boards right): the refined
reader beats the unrefined reader of exp-075 (same training pictures and steps) by at least 0.05 in whole boards right
on at least three of these conditions: board anywhere, size 5.5, size 9.0, size 9.5, noise 0.3, contrast 0.3. REFUTED
if it beats the unrefined reader by at least 0.05 on none of them.

{DECISION_CRITERIA}"""


def register():
    register_once(Store("store"), experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
                  changes="new: refiner (second look at a wide crop) between the locator and the reader",
                  conditions={"task_ref": "connect4@v2", "benchmark_ref": "connect4-benchmark@v1", "config": {},
                              "seed": 7901, "champion": "connect4-L5-pol-00190"},
                  prior_art=["exp-075-find-the-board"], tags=["swarm-perception", "round-5"])


def run(out, sizes, nseeds, loc_steps, rd_steps, ref_steps, pair):
    ex = Store("store").experiments.get(EXPERIMENT_ID)
    if ex is None or ex.hypothesis.strip() != HYPOTHESIS.strip():
        raise SystemExit("not registered with this exact text")
    import torch
    from perception.core import load_champion, champion_q, make_positions, position_keys, obs_to_labels, labels_to_obs
    from perception.canvas import (make_pictures, train_locator, train_reader, train_refiner, RefinedFinderReader,
                                   read_canvas, crop_board)
    from harness.tasks.connect4_ladder import SolverLadderBenchmark
    out.mkdir(parents=True, exist_ok=True)
    resfile = out / "exp079.jsonl"
    champ = load_champion(); q = champion_q(champ); bench = SolverLadderBenchmark()
    test_obs = make_positions(500, 424250, champ)
    keys = position_keys(test_obs)
    test_lab = np.stack([obs_to_labels(o) for o in test_obs])
    for seed in range(7501, 7501 + nseeds):
        for size in sizes:
            t0 = time.time()
            tr = make_positions(size, seed * 10 + size, champ, exclude=keys)
            lab = np.stack([obs_to_labels(o) for o in tr])
            rng = np.random.default_rng(seed)
            pics, p = make_pictures(tr, rng, **TRAIN)
            loc = train_locator(pics, p, seed, loc_steps)
            ref = train_refiner(pics, p, seed, ref_steps)
            rd = train_reader(pics, p, lab, seed, rd_steps)
            model = RefinedFinderReader(loc, ref, rd, rounds=2)
            ttrain = time.time() - t0
            for cond, kw in TESTS.items():
                rngt = np.random.default_rng(99)
                tp, tpar = make_pictures(test_obs, rngt, **kw)
                pred, par = read_canvas(model, tp)
                truth = np.stack([tpar["oy"], tpar["ox"], tpar["s"]], 1)
                err = np.abs(par - truth).mean(0)
                rec = dict(seed=seed, size=size, condition=cond, cell=float((pred == test_lab).mean()),
                           board=float((pred == test_lab).all(axis=(1, 2)).mean()),
                           err_corner_px=float(err[:2].mean()), err_cellsize_px=float(err[2]), train_s=ttrain)
                if pair and cond in PAIR_CONDITIONS and seed == 7501:
                    def pairq(obs, kw=kw, model=model, rr=np.random.default_rng(5)):
                        pic, _ = make_pictures(obs[None], rr, **kw)
                        with torch.no_grad():
                            x = torch.from_numpy(pic)[:, None]
                            pp = model.estimate(x)
                            lg = model.reader(crop_board(x, pp[:, 0], pp[:, 1], pp[:, 2]))
                        return q(labels_to_obs(lg.argmax(1)[0].numpy()))
                    rec["pair_score"] = bench.score(pairq).score
                print(json.dumps(rec), flush=True)
                with resfile.open("a") as f:
                    f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    r = sub.add_parser("run"); r.add_argument("--out", type=Path, required=True)
    r.add_argument("--sizes", default="1000"); r.add_argument("--seeds", type=int, default=2)
    r.add_argument("--loc-steps", type=int, default=400); r.add_argument("--rd-steps", type=int, default=500)
    r.add_argument("--ref-steps", type=int, default=400); r.add_argument("--pair", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "register":
        register()
    else:
        run(a.out, [int(x) for x in a.sizes.split(",")], a.seeds, a.loc_steps, a.rd_steps, a.ref_steps, a.pair)
