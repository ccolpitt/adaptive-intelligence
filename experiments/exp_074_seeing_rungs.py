"""exp-074: the first rungs of the seeing curriculum, and whether they help reading a board.

    python experiments/exp_074_seeing_rungs.py register
    python experiments/exp_074_seeing_rungs.py run --out DIR
"""
import argparse, json, sys, time
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import DECISION_CRITERIA, Store, register_once  # noqa: E402

EXPERIMENT_ID = "exp-074-seeing-rungs"

HYPOTHESIS = f"""\
CONTEXT: The seeing curriculum starts with a light-dark edge in a small patch, then a disc
in a cell, then a whole board. The project's central question is whether a network first
taught the early rungs learns the later one from fewer examples.

HYPOTHESIS: if the convolution layers of the picture reader are first trained on two exact
small tasks (rung 1: does this 10 by 10 pixel patch contain a light-dark boundary; rung 2:
does this 10 by 10 patch hold a light disc in a 6 pixel cell, or only an empty dark hole),
using patches made without any board, then the reader learns to read whole boards from
fewer pictures than the same reader started from random weights.

PREDICTION: with 3 board pictures and with 10 board pictures (6 runs each, different seeds,
same training budget of 8,000 picture passes, same 1,000 held-out positions), the mean share
of whole boards read right is at least 0.10 higher for the reader that was taught the two
rungs first, at 10 pictures. REFUTED if the difference at 10 pictures is below 0.02 or
negative. The two rungs themselves count as learned when accuracy on 2,000 held-out patches
is at least 0.99.

{DECISION_CRITERIA}"""
VK = dict(cells=(6,), shift=2, noise=(0.0, 0.1))


def register():
    register_once(Store("store"), experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
                  changes="new: pre-training of the reader's convolution layers on an edge task and a disc task",
                  conditions={"task_ref": "connect4@v2", "benchmark_ref": "connect4-benchmark@v1", "config": {},
                              "seed": 7401},
                  prior_art=["exp-071-picture-frontend-v2"], tags=["swarm-perception", "round-4"])


def edge_patches(n, rng):
    """10x10 patches: half contain a step edge (a straight boundary at a random angle class and
    position between two grey levels at least 0.25 apart), half are flat; plus noise 0 to 0.1."""
    X = np.zeros((n, 1, 10, 10), np.float32); y = np.zeros(n, np.float32)
    yy, xx = np.mgrid[0:10, 0:10]
    for i in range(n):
        a, b = rng.uniform(0.05, 0.95, 2)
        if rng.random() < 0.5:
            while abs(a - b) < 0.25:
                a, b = rng.uniform(0.05, 0.95, 2)
            t = rng.uniform(2, 8)
            kind = rng.integers(4)
            m = [xx > t, yy > t, (xx + yy) > t * 2 - 1, (xx - yy) > t - 5][kind]
            X[i, 0] = np.where(m, a, b); y[i] = 1
        else:
            X[i, 0] = a + 0.0 * xx
        X[i, 0] += rng.normal(0, rng.uniform(0, 0.1), (10, 10))
    return np.clip(X, 0, 1), y


def disc_patches(n, rng):
    """10x10 patches holding one 6-pixel cell at a random offset (0 to 4): a light disc (mine or
    theirs) or an empty dark hole, on the frame grey; noise 0 to 0.1."""
    from perception.render import _disc, FRAME, HOLE, MINE, THEIRS
    X = np.full((n, 1, 10, 10), FRAME, np.float32); y = np.zeros(n, np.float32)
    d = _disc(6)
    for i in range(n):
        oy, ox = rng.integers(0, 5, 2)
        full = rng.random() < 0.5
        val = (MINE if rng.random() < 0.5 else THEIRS) if full else HOLE
        X[i, 0, oy:oy + 6, ox:ox + 6] = FRAME + d * (val - FRAME)
        y[i] = float(full)
        X[i, 0] += rng.normal(0, rng.uniform(0, 0.1), (10, 10))
    return np.clip(X, 0, 1), y


def run(out):
    ex = Store("store").experiments.get(EXPERIMENT_ID)
    if ex is None or ex.hypothesis.strip() != HYPOTHESIS.strip():
        raise SystemExit("not registered with this exact text")
    import copy, torch, torch.nn as nn, torch.nn.functional as F
    from perception.core import (load_champion, make_positions, position_keys, render_batch, FrontEnd, train_frontend,
                                 reading_scores, obs_to_labels)
    out.mkdir(parents=True, exist_ok=True)
    resfile = out / "exp074.jsonl"
    champ = load_champion()
    test_obs = make_positions(1000, 424245, champ); keys = position_keys(test_obs)
    test_pics = render_batch(test_obs, np.random.default_rng(8), VK)
    test_lab = np.stack([obs_to_labels(o) for o in test_obs])
    for seed in range(7401, 7407):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        pre = FrontEnd()
        readout = nn.Linear(16, 2)           # one logit per rung
        params = list(pre.body.parameters()) + list(readout.parameters())
        opt = torch.optim.Adam(params, lr=3e-3)
        ex_e, ey_e = edge_patches(3000, rng); ex_d, ey_d = disc_patches(3000, rng)
        te_e, tey_e = edge_patches(2000, np.random.default_rng(1)); te_d, tey_d = disc_patches(2000, np.random.default_rng(2))
        pre.train()
        for step in range(500):
            for k, (X, Y) in enumerate(((ex_e, ey_e), (ex_d, ey_d))):
                idx = rng.integers(0, 3000, 64)
                z = pre.body(torch.from_numpy(X[idx])).mean((2, 3))
                loss = F.binary_cross_entropy_with_logits(readout(z)[:, k], torch.from_numpy(Y[idx]))
                opt.zero_grad(); loss.backward(); opt.step()
        pre.eval()
        with torch.no_grad():
            acc = []
            for k, (X, Y) in enumerate(((te_e, tey_e), (te_d, tey_d))):
                z = pre.body(torch.from_numpy(X)).mean((2, 3))
                acc.append(float(((readout(z)[:, k] > 0).float() == torch.from_numpy(Y)).float().mean()))
        for size in (3, 10):
            tr = make_positions(size, seed * 100 + size, champ, exclude=keys)
            pics = render_batch(tr, np.random.default_rng(seed), VK)
            lab = np.stack([obs_to_labels(o) for o in tr])
            epochs = 8000 // size
            for arm in ("scratch", "taught"):
                torch.manual_seed(seed)
                net = FrontEnd()
                if arm == "taught":
                    net.body.load_state_dict(copy.deepcopy(pre.body.state_dict()))
                net = train_frontend(pics, lab, seed, epochs=epochs, net=net)
                cell, board = reading_scores(net, test_pics, test_lab)
                rec = dict(seed=seed, size=size, arm=arm, test_cell=cell, test_board=board,
                           rung_accuracy_edge=acc[0], rung_accuracy_disc=acc[1])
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
