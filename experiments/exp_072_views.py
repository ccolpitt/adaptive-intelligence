"""exp-072: does a picture reader trained on some views read others? Where does it break?

    python experiments/exp_072_views.py register
    python experiments/exp_072_views.py run --out DIR
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import DECISION_CRITERIA, Store, register_once  # noqa: E402

EXPERIMENT_ID = "exp-072-picture-views"

HYPOTHESIS = f"""\
CONTEXT: exp-071 trains a picture reader on one view: 6 pixels per cell, the board
shifted by up to 2 pixels, noise of standard deviation up to 0.1. A reader that
only works on the view it was trained on is not a reader of boards. This asks
where it stops working.

HYPOTHESIS: a reader trained on 1,000 pictures of one view (the narrow reader) fails
outside it, and a reader trained on 1,000 pictures drawn from a wider spread of
views (the broad reader: 5, 6 or 7 pixels per cell, shifts up to 3 pixels,
noise up to 0.2, brightness within plus or minus 0.15, contrast 0.6 to 1.2) holds
inside that spread and still fails far outside it.

PREDICTION (mean over three runs; 500 held-out positions per condition; 'whole
boards right' means all 42 cells right): (1) on cell sizes 4 and 9 (never seen by
either reader) the narrow reader gets fewer than 90% of whole boards right, and
the broad reader gets at least 90% on size 5 and 7 (inside its range). (2) Beyond
its range the broad reader falls below 90% of whole boards right for at least
one of: cell size 10, shift 5, noise 0.4, contrast 0.3. (3) The champion behind a
reader scores at least 0.60 whenever that reader gets at least 95% of whole boards
right in the same condition, and below 0.55 whenever it gets under 50%. REFUTED if
the narrow reader gets at least 90% of whole boards right on both size 4 and size 9.

{DECISION_CRITERIA}"""

TRAIN_BROAD = dict(cells=(5, 6, 7), shift=3, noise=(0.0, 0.2), brightness=(-0.15, 0.15), contrast=(0.6, 1.2))
TRAIN_NARROW = dict(cells=(6,), shift=2, noise=(0.0, 0.1))
TESTS = {
    "narrow view (size 6, shift 2, noise <=0.1)": TRAIN_NARROW,
    "size 4": dict(cells=(4,), shift=2, noise=(0.0, 0.1)),
    "size 5": dict(cells=(5,), shift=2, noise=(0.0, 0.1)),
    "size 7": dict(cells=(7,), shift=2, noise=(0.0, 0.1)),
    "size 8": dict(cells=(8,), shift=2, noise=(0.0, 0.1)),
    "size 9": dict(cells=(9,), shift=2, noise=(0.0, 0.1)),
    "size 10": dict(cells=(10,), shift=2, noise=(0.0, 0.1)),
    "shift 0": dict(cells=(6,), shift=0, noise=(0.0, 0.1)),
    "shift 3": dict(cells=(6,), shift=3, noise=(0.0, 0.1)),
    "shift 4": dict(cells=(6,), shift=4, noise=(0.0, 0.1)),
    "shift 5": dict(cells=(6,), shift=5, noise=(0.0, 0.1)),
    "noise 0.2": dict(cells=(6,), shift=2, noise=(0.2, 0.2)),
    "noise 0.3": dict(cells=(6,), shift=2, noise=(0.3, 0.3)),
    "noise 0.4": dict(cells=(6,), shift=2, noise=(0.4, 0.4)),
    "brightness -0.3": dict(cells=(6,), shift=2, noise=(0.0, 0.1), brightness=(-0.3, -0.3)),
    "brightness +0.3": dict(cells=(6,), shift=2, noise=(0.0, 0.1), brightness=(0.3, 0.3)),
    "contrast 0.5": dict(cells=(6,), shift=2, noise=(0.0, 0.1), contrast=(0.5, 0.5)),
    "contrast 0.3": dict(cells=(6,), shift=2, noise=(0.0, 0.1), contrast=(0.3, 0.3)),
}
PAIR_CONDITIONS = ["narrow view (size 6, shift 2, noise <=0.1)", "size 4", "size 9", "shift 4", "noise 0.3",
                   "contrast 0.3", "brightness -0.3", "size 5", "size 7"]


def register():
    register_once(Store("store"), experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
                  changes="new: reader trained on a broad spread of views, tested one factor at a time",
                  conditions={"task_ref": "connect4@v2", "benchmark_ref": "connect4-benchmark@v1", "config": {},
                              "seed": 7101, "champion": "connect4-L5-pol-00190"},
                  prior_art=["exp-070-picture-frontend", "exp-071-picture-frontend-v2"], tags=["swarm-perception", "round-4"])


def run(out):
    ex = Store("store").experiments.get(EXPERIMENT_ID)
    if ex is None or ex.hypothesis.strip() != HYPOTHESIS.strip():
        raise SystemExit("not registered with this exact text")
    import torch
    from perception.core import (load_champion, champion_q, make_positions, position_keys, render_batch, FrontEnd,
                                 train_multi, train_frontend, read_pictures, Pair, obs_to_labels, np)
    from perception.render import sample_view
    from harness.tasks.connect4_ladder import SolverLadderBenchmark
    out.mkdir(parents=True, exist_ok=True)
    resfile = out / "exp072.jsonl"
    champ = load_champion(); q = champion_q(champ); bench = SolverLadderBenchmark()
    test_obs = make_positions(500, 424243, champ)
    keys = position_keys(test_obs)
    test_lab = np.stack([obs_to_labels(o) for o in test_obs])
    for seed in (7101, 7102, 7103):
        tr = make_positions(1000, seed, champ, exclude=keys)
        lab = np.stack([obs_to_labels(o) for o in tr])
        rng = np.random.default_rng(seed)
        # broad reader: split the 1000 positions over the sizes 5, 6, 7; each picture drawn with its own view
        groups = []
        for k, cell in enumerate((5, 6, 7)):
            sl = slice(k * 334, min(1000, (k + 1) * 334))
            kw = dict(TRAIN_BROAD, cells=(cell,))
            groups.append((render_batch(tr[sl], rng, kw), lab[sl]))
        broad = train_multi(groups, seed, steps=600)
        narrow = FrontEnd(); narrow.load_state_dict(torch.load(out / f"fe_1000_{seed - 100}.pt"))
        narrow.eval()   # the 1000-picture reader of exp-071, seed 7001..7003
        for name, net in (("narrow", narrow), ("broad", broad)):
            for cond, kw in TESTS.items():
                rngt = np.random.default_rng(99)
                pics = render_batch(test_obs, rngt, kw)
                pred = read_pictures(net, pics)
                rec = dict(seed=seed, reader=name, condition=cond, cell=float((pred == test_lab).mean()),
                           board=float((pred == test_lab).all(axis=(1, 2)).mean()))
                if cond in PAIR_CONDITIONS:
                    pair = Pair(net, q, lambda r, kw=kw: sample_view(r, **kw), seed=seed)
                    rec["pair_score"] = bench.score(pair).score
                print(json.dumps(rec), flush=True)
                with resfile.open("a") as f:
                    f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    r = sub.add_parser("run"); r.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    register() if a.cmd == "register" else run(a.out)
