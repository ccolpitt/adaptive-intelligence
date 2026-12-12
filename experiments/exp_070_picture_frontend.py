"""exp-070: a small network that reads a picture of a Connect Four board, put in
front of the unchanged champion.

    register:  python experiments/exp_070_picture_frontend.py register
    run:       python experiments/exp_070_picture_frontend.py run --out DIR [--sizes 100,300,1000,3000] [--seeds 7001,7002,7003]

Run with: PYTHONPATH=<worktree> taskset -c 8 and the thread variables set to 1.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import DECISION_CRITERIA, Store, register_once  # noqa: E402

EXPERIMENT_ID = "exp-070-picture-frontend"

HYPOTHESIS = f"""\
CONTEXT: The Connect Four champion (connect4-L5-pol-00190) is given the board
as two grids of ones and zeros (my pieces, their pieces). A person sees light
and has to find the pieces first. The person asked for the same policy to take
the board in a different representation, starting simply: a picture.

HYPOTHESIS: a small convolutional network (about 5,500 weights: three 3x3
convolution layers of 16 channels, an average pool to the 6 by 7 grid, two 1x1
convolutions) trained to name each of the 42 cells empty / mine / theirs from a
grey-scale picture (6 pixels per cell, board shifted by up to 2 pixels in each
direction, Gaussian pixel noise with standard deviation uniform in 0 to 0.1)
learns to read pictures of positions it never saw, and the unchanged champion
playing from what it reads scores about what it scores from the true board.

PREDICTION: trained on 3,000 pictures (mean over three training runs with
different seeds, tested on 2,000 held-out positions drawn through the same
views): at least 99.0% of cells right and at least 90% of whole boards right;
and the pair (front end then champion, no search, standard 14 openings, 168
games, views drawn per move from the same distribution) scores within 0.05 of
the champion's own 0.7054. REFUTED if, with 3,000 pictures, the share of cells
right is below 95% or the pair scores more than 0.10 below 0.7054. With a
perfect reader (the true board) the pair must score exactly 0.7054; that is a
check on the wiring and is verified first. One run per size per seed; three seeds.

{DECISION_CRITERIA}"""


def register():
    store = Store("store")
    register_once(
        store, experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
        changes="new: a picture renderer and a picture-reading front end placed before the champion; champion untouched",
        conditions={"task_ref": "connect4@v2", "benchmark_ref": "connect4-benchmark@v1", "config": {}, "seed": 7001, "champion": "connect4-L5-pol-00190", "benchmark": "connect4-benchmark@v1 standard openings, no search",
                    "seeds": [7001, 7002, 7003], "representation": "grey-scale picture, 6 px cells"},
        prior_art="none",
        tags=["swarm-perception", "round-4"])


def run(out: Path, sizes, seeds, epoch_passes=50_000, ch=16):
    store = Store("store")
    ex = store.experiments.get(EXPERIMENT_ID)
    if ex is None or ex.hypothesis.strip() != HYPOTHESIS.strip():
        raise SystemExit("not registered with this exact text")
    from perception.core import (load_champion, champion_q, make_positions, position_keys, render_batch,
                                 FrontEnd, train_frontend, reading_scores, Pair, obs_to_labels, np, n_params)
    from perception.render import sample_view
    from harness.tasks.connect4_ladder import SolverLadderBenchmark
    out.mkdir(parents=True, exist_ok=True)
    resfile = out / "exp070.jsonl"
    done = {(r["size"], r["seed"]) for r in map(json.loads, resfile.read_text().splitlines())} if resfile.exists() else set()
    champ = load_champion(); q = champion_q(champ)
    bench = SolverLadderBenchmark()
    VK = dict(cells=(6,), shift=2, noise=(0.0, 0.1))
    # held-out test positions: fixed seed, never in any training set
    test_obs = make_positions(2000, 424242, champ)
    test_keys = position_keys(test_obs)
    rng_t = np.random.default_rng(555)
    test_pics = render_batch(test_obs, rng_t, VK)
    test_lab = np.stack([obs_to_labels(o) for o in test_obs])
    for size in sizes:
        for seed in seeds:
            if (size, seed) in done:
                continue
            t0 = time.time()
            tr_obs = make_positions(size, seed * 1000 + size, champ, exclude=test_keys)
            rng = np.random.default_rng(seed)
            pics = render_batch(tr_obs, rng, VK)
            lab = np.stack([obs_to_labels(o) for o in tr_obs])
            epochs = int(min(300, max(15, epoch_passes // size)))
            net = train_frontend(pics, lab, seed, epochs=epochs, net=FrontEnd(ch))
            cell, board = reading_scores(net, test_pics, test_lab)
            tr_cell, tr_board = reading_scores(net, pics, lab)
            pair = Pair(net, q, lambda r: sample_view(r, **VK), seed=seed)
            res = bench.score(pair)
            rec = dict(size=size, seed=seed, epochs=epochs, params=n_params(net), test_cell=cell, test_board=board,
                       train_cell=tr_cell, train_board=tr_board, pair_score=res.score,
                       per_rung=res.detail["per_rung"], moves=pair.reads, boards_misread=pair.wrong_boards / pair.reads,
                       cells_misread=pair.wrong_cells / pair.cells, seconds=time.time() - t0)
            print(json.dumps(rec), flush=True)
            with resfile.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            import torch
            torch.save(net.state_dict(), out / f"fe_{size}_{seed}.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    r = sub.add_parser("run")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--sizes", default="100,300,1000,3000")
    r.add_argument("--seeds", default="7001,7002,7003")
    a = ap.parse_args()
    if a.cmd == "register":
        register()
    else:
        run(a.out, [int(x) for x in a.sizes.split(",")], [int(x) for x in a.seeds.split(",")])
