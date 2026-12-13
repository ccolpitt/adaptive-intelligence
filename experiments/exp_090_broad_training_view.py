"""exp-075: a reader that first finds the board (corner and cell size), then reads it.

    python experiments/exp_075_find_the_board.py register
    python experiments/exp_075_find_the_board.py run --out DIR [--sizes 30,100,300,1000] [--seeds 3]
"""
import argparse, json, sys, time
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import DECISION_CRITERIA, Store, register_once  # noqa: E402

EXPERIMENT_ID = "exp-090-broad-training-view"

HYPOTHESIS = f"""\
CONTEXT: In round five (exp-075) the board finder and reader were trained on noise 0 to 0.1, brightness -0.15 to
0.15 and contrast 0.6 to 1.2, and broke outside that: whole boards right fell to 13.5% at noise 0.3, 63.7% and 45.2% at
brightness -0.3 and +0.3, and 69.7% at contrast 0.3 (1,000 pictures, 3 runs). The test view and the code are the same here.

HYPOTHESIS: the breaks come from the narrow training spread. The same locator, crop and reader, trained on pictures
with noise 0 to 0.3, brightness -0.3 to 0.3 and contrast 0.3 to 1.5 (cell size and place as before), read noisy and
badly lit boards, at little cost on the trained-size, clean pictures.

TRAINING VIEW: cell size 6.0 to 8.0 pixels; board centre within 10 pixels (down) and 12 pixels (across) of the canvas centre;
noise 0 to 0.3; brightness -0.3 to 0.3; contrast 0.3 to 1.5. Locator 600 steps, reader 800 steps (round five: 400 and 500).

PREDICTION (2 runs, 500 held-out positions per condition, whole boards = all 42 cells right, 1,000 training pictures):
(1) noise 0.3: at least 80% of whole boards right (round five: 13.5%); (2) brightness -0.3 and +0.3 and contrast 0.3: each at
least 90% (round five 63.7%, 45.2%, 69.7%); (3) on the round-five test view at 'board anywhere' the score stays within 5 points
of 96.5%; (4) noise 0.4, outside even the broad range, stays below 60%. REFUTED if noise 0.3 is below 50% or if
'board anywhere' falls more than 10 points.

{DECISION_CRITERIA}"""

TRAIN = dict(s=(6.0, 8.0), centre_window=(10, 12), noise=(0.0, 0.3), bright=(-0.3, 0.3), contrast=(0.3, 1.5))
R5VIEW = dict(s=(6.0, 8.0), centre_window=(10, 12), noise=(0.0, 0.1), bright=(-0.15, 0.15), contrast=(0.6, 1.2))
ANY = dict(R5VIEW, centre_window=None)
BASE = dict(s=(6.0, 8.0), centre_window=None, noise=(0.0, 0.1), bright=(0.0, 0.0), contrast=(1.0, 1.0))


def fixed(x):
    return (x, x + 1e-3)


TESTS = {
    "trained view (round-five view)": R5VIEW,
    "broad training view": TRAIN,
    "board anywhere (trained sizes, lighting)": ANY,
    "size 5.0": dict(ANY, s=fixed(5.0)),
    "size 5.5": dict(ANY, s=fixed(5.5)),
    "size 6.5 (between trained)": dict(ANY, s=fixed(6.5)),
    "size 8.5": dict(ANY, s=fixed(8.5)),
    "size 9.0": dict(ANY, s=fixed(9.0)),
    "size 9.5": dict(ANY, s=fixed(9.5)),
    "noise 0.2": dict(ANY, noise=fixed(0.2)),
    "noise 0.3": dict(ANY, noise=fixed(0.3)),
    "noise 0.4": dict(ANY, noise=fixed(0.4)),
    "brightness -0.3": dict(ANY, bright=fixed(-0.3)),
    "brightness +0.3": dict(ANY, bright=fixed(0.3)),
    "contrast 0.5": dict(ANY, contrast=fixed(0.5)),
    "contrast 0.3": dict(ANY, contrast=fixed(0.3)),
    "contrast 1.5": dict(ANY, contrast=fixed(1.5)),
    "all hard at once (size 5.5-9.5, noise 0.2, contrast 0.5, brightness +-0.3)":
        dict(ANY, s=(5.5, 9.5), noise=fixed(0.2), contrast=fixed(0.5), bright=(-0.3, 0.3)),
}
PAIR_CONDITIONS = ["trained view (round-five view)", "board anywhere (trained sizes, lighting)", "size 5.0", "size 9.0", "noise 0.3",
                   "contrast 0.5"]


def register():
    register_once(Store("store"), experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
                  changes="new: locator (corner and cell size) + crop + reader on a larger canvas",
                  conditions={"task_ref": "connect4@v2", "benchmark_ref": "connect4-benchmark@v1", "config": {},
                              "seed": 9001, "champion": "connect4-L5-pol-00190"},
                  prior_art=["exp-075-find-the-board"], tags=["swarm-perception", "round-6"])


def run(out, sizes, nseeds, loc_steps, rd_steps, first=9001):
    ex = Store("store").experiments.get(EXPERIMENT_ID)
    if ex is None or ex.hypothesis.strip() != HYPOTHESIS.strip():
        raise SystemExit("not registered with this exact text")
    import torch
    from perception.core import load_champion, champion_q, make_positions, position_keys, obs_to_labels, labels_to_obs
    from perception.canvas import (make_pictures, render_canvas, sample_params, Locator, CropReader, BoardFinderReader,
                                   train_locator, train_reader, read_canvas)
    from harness.tasks.connect4_ladder import SolverLadderBenchmark
    out.mkdir(parents=True, exist_ok=True)
    resfile = out / "exp090.jsonl"
    champ = load_champion(); q = champion_q(champ); bench = SolverLadderBenchmark()
    test_obs = make_positions(500, 424250, champ)
    keys = position_keys(test_obs)
    test_lab = np.stack([obs_to_labels(o) for o in test_obs])
    for seed in range(first, first + nseeds):
        for size in sizes:
            t0 = time.time()
            tr = make_positions(size, seed * 10 + size, champ, exclude=keys)
            lab = np.stack([obs_to_labels(o) for o in tr])
            rng = np.random.default_rng(seed)
            pics, p = make_pictures(tr, rng, **TRAIN)
            loc = train_locator(pics, p, seed, loc_steps)
            rd = train_reader(pics, p, lab, seed, rd_steps)
            model = BoardFinderReader(loc, rd)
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
                if cond in PAIR_CONDITIONS and size in (300, 1000) and seed == 9001:
                    def pairq(obs, kw=kw, model=model, rr=np.random.default_rng(5)):
                        pic, _ = make_pictures(obs[None], rr, **kw)
                        with torch.no_grad():
                            x = torch.from_numpy(pic)[:, None]
                            pp = model.locator(x)
                            from perception.canvas import crop_board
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
    r.add_argument("--sizes", default="300,1000"); r.add_argument("--seeds", type=int, default=2)
    r.add_argument("--loc-steps", type=int, default=600); r.add_argument("--rd-steps", type=int, default=800); r.add_argument("--first-seed", type=int, default=9001)
    a = ap.parse_args()
    if a.cmd == "register":
        register()
    else:
        run(a.out, [int(x) for x in a.sizes.split(",")], a.seeds, a.loc_steps, a.rd_steps, a.first_seed)
