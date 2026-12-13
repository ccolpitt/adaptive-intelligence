"""exp-077: movement. Two frames of one board, one move apart; which column was just played?

    python experiments/exp_077_movement.py register
    python experiments/exp_077_movement.py run --out DIR [--seeds 3] [--sizes 30,100,300]
"""
import argparse, copy, json, sys, time
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import DECISION_CRITERIA, Store, register_once  # noqa: E402

EXPERIMENT_ID = "exp-077-movement"
NB = int(__import__("os").environ.get("NB", 500))   # steps for the single-board reader

HYPOTHESIS = f"""\
CONTEXT: The seeing curriculum's movement rung is the first task that needs two moments. A picture pair shows the same
Connect Four board before and after one piece is dropped (same camera shift in both frames, independent noise of up to
0.1, 6 pixels per cell, shift up to 2 pixels, the mover's pieces bright in both frames). The task: which of the 7
columns was just played. Chance is 1/7 = 0.143.

HYPOTHESIS: how the two frames are shown to the network matters for how many pairs it needs. Four ways are compared,
all with the same size of body (four 3x3 convolutions, 16 channels): (stack) the frames as two input channels;
(diff) one channel holding the difference of the frames; (late) the same one-channel body applied to each frame
and the two feature maps subtracted; (late-from-board) the same as late but with the body first taught to read
single boards from 1,000 board pictures. A fifth, two-step, uses that board reader on each frame and names the
column where the two read boards differ.

PREDICTION (mean of 3 runs, 1,000 held-out pairs, 400 training steps): at 100 pairs the late-from-board arm picks
the right column for at least 0.20 more pairs (as a share) than the late arm trained from random weights; and at
300 pairs at least one of the three arms from random weights reaches 0.95. REFUTED if at 100 pairs the
late-from-board arm is less than 0.02 above the late arm.

{DECISION_CRITERIA}"""


def register():
    register_once(Store("store"), experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
                  changes="new: two-frame movement task, four ways to show the frames",
                  conditions={"task_ref": "connect4@v2", "benchmark_ref": "connect4-benchmark@v1", "config": {},
                              "seed": 7701},
                  prior_art=["exp-075-find-the-board", "exp-076-seeing-curriculum"], tags=["swarm-perception", "round-5"])


def run(out, nseeds, sizes, steps):
    ex = Store("store").experiments.get(EXPERIMENT_ID)
    if ex is None or ex.hypothesis.strip() != HYPOTHESIS.strip():
        raise SystemExit("not registered with this exact text")
    import torch, torch.nn.functional as F
    from perception.core import load_champion, make_positions, position_keys, obs_to_labels
    from perception.render import View, render
    from perception.canvas import CropReader, train_reader
    from perception.seeing import MoveNet, make_move_pairs, move_key, render_pair
    out.mkdir(parents=True, exist_ok=True)
    resfile = out / "exp077.jsonl"
    champ = load_champion()
    t1, t2, tc = make_move_pairs(1000, 424270)
    test_keys = {move_key(a, c) for a, c in zip(t1, tc)}

    def views(n, rng):
        return [View(cell=6, margin=2, dx=int(rng.integers(-2, 3)), dy=int(rng.integers(-2, 3)),
                     noise=float(rng.uniform(0, 0.1))) for _ in range(n)]

    def pair_pics(o1, o2, rng):
        vs = views(len(o1), rng)
        return torch.from_numpy(np.stack([render_pair(a, b, v, rng) for a, b, v in zip(o1, o2, vs)]))

    test_x = pair_pics(t1, t2, np.random.default_rng(3)); test_y = torch.from_numpy(tc)

    def acc(net):
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(test_x[i:i + 250]).argmax(1) for i in range(0, 1000, 250)])
        net.train()
        return float((pred == test_y).float().mean())

    def log(rec):
        print(json.dumps(rec), flush=True)
        with resfile.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    for seed in range(7701, 7701 + nseeds):
        rng = np.random.default_rng(seed)
        # board reader (the earlier rung) on 1,000 single-board pictures
        bo = make_positions(1000, seed * 7, champ)
        blab = np.stack([obs_to_labels(o) for o in bo])
        bp = np.stack([render(o, v, rng) for o, v in zip(bo, views(1000, rng))])
        from perception.canvas import jitter_params  # noqa
        torch.manual_seed(seed)
        reader = CropReader(norm="gn")
        opt = torch.optim.Adam(reader.parameters(), lr=2e-3)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=NB)
        bx = torch.from_numpy(bp)[:, None]; by = torch.from_numpy(blab)
        reader.train()
        for _ in range(NB):
            idx = torch.from_numpy(rng.choice(1000, 64, replace=False))
            loss = F.cross_entropy(reader(bx[idx]), by[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        reader.eval()
        with torch.no_grad():
            r1 = torch.cat([reader(test_x[i:i + 250, :1]).argmax(1) for i in range(0, 1000, 250)]).numpy()
            r2 = torch.cat([reader(test_x[i:i + 250, 1:]).argmax(1) for i in range(0, 1000, 250)]).numpy()
        diffc = (r1 != r2).any(1)                          # (n,7): column where something changed
        two_step = np.array([int(np.argmax(d)) if d.any() else 0 for d in diffc])
        log(dict(seed=seed, size=1000, arm="two-step (board reader on each frame)",
                 test_acc=float((two_step == tc).mean())))
        for size in sizes:
            o1, o2, c = make_move_pairs(size, seed * 100 + size, exclude=test_keys)
            x = pair_pics(o1, o2, np.random.default_rng(seed)); y = torch.from_numpy(c)
            for arm in ("stack", "diff", "late", "late-from-board"):
                torch.manual_seed(seed)
                net = MoveNet("late" if arm == "late-from-board" else arm)
                if arm == "late-from-board":
                    net.body.load_state_dict(copy.deepcopy(reader.body.state_dict()))
                opt = torch.optim.Adam(net.parameters(), lr=2e-3)
                sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
                net.train()
                for _ in range(steps):
                    idx = torch.from_numpy(np.random.default_rng(_ + seed).choice(len(x), min(64, len(x)), replace=False))
                    loss = F.nll_loss(net(x[idx]), y[idx])
                    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                log(dict(seed=seed, size=size, arm=arm, test_acc=acc(net)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    r = sub.add_parser("run"); r.add_argument("--out", type=Path, required=True)
    r.add_argument("--seeds", type=int, default=3); r.add_argument("--sizes", default="3,10,30,100")
    r.add_argument("--steps", type=int, default=400)
    a = ap.parse_args()
    if a.cmd == "register":
        register()
    else:
        run(a.out, a.seeds, [int(x) for x in a.sizes.split(",")], a.steps)
