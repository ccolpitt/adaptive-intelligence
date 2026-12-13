"""exp-076: the seeing curriculum, taught to a 99% bar with open weights and mixed lessons.

    python experiments/exp_076_seeing_curriculum.py register
    python experiments/exp_076_seeing_curriculum.py run --out DIR [--seeds 6]
"""
import argparse, copy, json, sys, time
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import DECISION_CRITERIA, Store, register_once  # noqa: E402

EXPERIMENT_ID = "exp-076-seeing-curriculum"

HYPOTHESIS = f"""\
CONTEXT: Round four taught a picture reader's convolution layers two small tasks (edge, disc) to only 93% and
96% on unseen patches, and found no help for reading a board. That was a weak test. Here four exact tasks on 12 by
12 pixel patches are taught in order to at least 99% on 2,000 unseen patches each: (1) is there a light-dark
edge; (2) which of four ways does it run (vertical, horizontal, two diagonals); (3) is there a disc or an empty
hole in a 6 pixel cell; (4) is the disc the brighter or the dimmer kind. Each new task is taught together with
the two earlier tasks that are doing worst (mixed lessons), the body's weights stay open, and the earlier tasks
are tested every 10 steps. Then the same body reads a board (the round-four reader: four convolutions of
16 channels, 6 pixels per cell, shift up to 2 pixels, noise up to 0.1).

HYPOTHESIS: a body taught the four patch tasks first reads a board from fewer board pictures than the same body
from random weights, and keeps the four patch tasks above 97% while it learns the board when board training is
mixed with the two worst patch tasks.

PREDICTION (6 runs per arm with different seeds, 1,000 held-out positions, board training budget fixed at 400
steps whatever the number of pictures): at 10 board pictures the mean share of whole boards right is at least
0.10 higher for the taught arm (open weights, mixed lessons) than for the scratch arm; and at the end of board
training each of the four patch tasks is still at least 0.97 right in the taught-mixed arm. REFUTED if the taught-mixed
arm is less than 0.02 above scratch at 10 pictures. Further arms for comparison: taught-frozen (body weights
fixed, only the board readout learns) and taught-open-plain (open, board training only, no mixed lessons).

{DECISION_CRITERIA}"""
BAR = 0.99


def register():
    register_once(Store("store"), experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
                  changes="new: four-rung patch curriculum taught to a 99% bar, mixed lessons, then board reading",
                  conditions={"task_ref": "connect4@v2", "benchmark_ref": "connect4-benchmark@v1", "config": {},
                              "seed": 7601},
                  prior_art=["exp-074-seeing-rungs"], tags=["swarm-perception", "round-5"])


def run(out, nseeds, sizes, board_steps):
    ex = Store("store").experiments.get(EXPERIMENT_ID)
    if ex is None or ex.hypothesis.strip() != HYPOTHESIS.strip():
        raise SystemExit("not registered with this exact text")
    import torch, torch.nn.functional as F
    from perception.core import load_champion, make_positions, position_keys, obs_to_labels
    from perception.render import View, render
    from perception.canvas import CropReader
    from perception.seeing import TASKS, patch_loss, patch_accuracy
    out.mkdir(parents=True, exist_ok=True)
    resfile = out / "exp076.jsonl"
    champ = load_champion()
    test_obs = make_positions(1000, 424260, champ); keys = position_keys(test_obs)
    test_lab = torch.from_numpy(np.stack([obs_to_labels(o) for o in test_obs]))

    def pics_for(obs, rng):
        return np.stack([render(o, View(cell=6, margin=2, dx=int(rng.integers(-2, 3)), dy=int(rng.integers(-2, 3)),
                                         noise=float(rng.uniform(0, 0.1))), rng) for o in obs])[:, None]
    test_pics = torch.from_numpy(pics_for(test_obs, np.random.default_rng(8)))

    def board_eval(net):
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(test_pics[i:i + 250]).argmax(1) for i in range(0, 1000, 250)])
        net.train()
        return float((pred == test_lab).float().mean()), float((pred == test_lab).flatten(1).all(1).float().mean())

    for seed in range(7601, 7601 + nseeds):
        t0 = time.time()
        from perception.seeing import teach_patch_tasks
        reader0, heads, steps_used, acc_after_pretrain, train, val = teach_patch_tasks(seed, BAR)
        rec = dict(seed=seed, kind="pretrain", steps=steps_used, acc=acc_after_pretrain, secs=time.time() - t0)
        print(json.dumps(rec), flush=True)
        with resfile.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        # ---- board reading
        for size in sizes:
            tr = make_positions(size, seed * 100 + size, champ, exclude=keys)
            lab = torch.from_numpy(np.stack([obs_to_labels(o) for o in tr]))
            X = torch.from_numpy(pics_for(tr, np.random.default_rng(seed)))
            for arm in ("scratch", "taught-mixed", "taught-open-plain", "taught-frozen"):
                torch.manual_seed(seed)
                net = CropReader(norm="gn")
                hd = copy.deepcopy(heads)
                if arm != "scratch":
                    net.body.load_state_dict(copy.deepcopy(reader0.body.state_dict()))
                if arm == "taught-frozen":
                    for p in net.body.parameters():
                        p.requires_grad_(False)
                    ps = list(net.head.parameters())
                else:
                    ps = list(net.parameters()) + (list(hd.parameters()) if arm == "taught-mixed" else [])
                lr = 2e-3
                opt = torch.optim.Adam(ps, lr=lr)
                sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=board_steps)
                net.train()
                if arm == "taught-frozen":
                    net.body.eval()
                worst = TASKS[:2]
                small_val = {t: tuple(a[:400] for a in val[t]) for t in TASKS}
                prng = np.random.default_rng(seed + 9)
                for step in range(board_steps):
                    loss = F.cross_entropy(net(X), lab)
                    if arm == "taught-mixed":
                        if step % 10 == 0:
                            acc = patch_accuracy(hd, net.body, small_val)
                            worst = sorted(TASKS, key=lambda t: acc[t])[:2]
                        for t in worst:
                            idx = prng.integers(0, 4000, 64)
                            loss = loss + patch_loss(hd, net.body, t, train[t][0][idx], train[t][1][idx])[0]
                    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                cell, board = board_eval(net)
                old_acc = patch_accuracy(hd, net.body, val) if arm in ("taught-mixed", "taught-open-plain") else None
                if arm == "taught-open-plain":
                    old_acc = patch_accuracy(heads, net.body, val)
                rec = dict(seed=seed, kind="board", size=size, arm=arm, test_cell=cell, test_board=board,
                           patch_acc_after=old_acc)
                print(json.dumps(rec), flush=True)
                with resfile.open("a") as f:
                    f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    r = sub.add_parser("run"); r.add_argument("--out", type=Path, required=True)
    r.add_argument("--seeds", type=int, default=6); r.add_argument("--sizes", default="3,10,30")
    r.add_argument("--board-steps", type=int, default=400)
    a = ap.parse_args()
    if a.cmd == "register":
        register()
    else:
        run(a.out, a.seeds, [int(x) for x in a.sizes.split(",")], a.board_steps)
