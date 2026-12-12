"""exp-073: learn to play straight from the picture, with the champion's own two heads kept frozen.

    python experiments/exp_073_direct.py register
    python experiments/exp_073_direct.py run --out DIR --sizes 300,1000,3000 --seeds 7201
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import DECISION_CRITERIA, Store, register_once  # noqa: E402

EXPERIMENT_ID = "exp-073-picture-direct"

HYPOTHESIS = f"""\
CONTEXT: Step 3 of the perception plan reads the board from the picture, then lets the
unchanged champion move from the symbols (exp-071). The alternative asked for by the
person is to attach a picture-reading body directly to the champion's two outputs.

HYPOTHESIS: a new body (about 60,000 weights) that turns a picture into the 64 by 6 by 7
numbers the champion's own convolution body would produce, feeding the champion's move
and value layers (kept frozen), can be trained from pictures alone to copy the champion's
move scores and position value on the same positions, with no board labels. It needs more
pictures than the two-step route of exp-071 to play as well, because it has to learn the
champion's internal code and not just the 42 cell labels.

PREDICTION: with 1,000 pictures (one run per size, same views as exp-071: 6 pixels per
cell, shift up to 2, noise up to 0.1), the picture policy chooses the same column as the
champion on at least 80% of 2,000 held-out positions, and scores at least 0.50 on the
standard 14 openings with no search. With the number of pictures at which exp-071's reader
gets at least 99% of cells right, the direct route scores lower than the two-step route by
at least 0.05. REFUTED if the direct route with 1,000 pictures scores at least as high as
the two-step route with 1,000 pictures (exp-071), within 0.02.

{DECISION_CRITERIA}"""
VK = dict(cells=(6,), shift=2, noise=(0.0, 0.1))


def register():
    register_once(Store("store"), experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
                  changes="new: picture body trained to match the champion's moves and values; champion heads frozen",
                  conditions={"task_ref": "connect4@v2", "benchmark_ref": "connect4-benchmark@v1", "config": {},
                              "seed": 7201, "champion": "connect4-L5-pol-00190"},
                  prior_art=["exp-071-picture-frontend-v2"], tags=["swarm-perception", "round-4"])


def run(out, sizes, seeds, init_from=None):
    ex = Store("store").experiments.get(EXPERIMENT_ID)
    if ex is None or ex.hypothesis.strip() != HYPOTHESIS.strip():
        raise SystemExit("not registered with this exact text")
    import torch, torch.nn.functional as F
    from perception.core import (load_champion, make_positions, position_keys, render_batch, PicturePolicy,
                                 obs_to_labels, np)
    from perception.render import sample_view, render
    from harness.tasks.connect4_ladder import SolverLadderBenchmark
    out.mkdir(parents=True, exist_ok=True)
    resfile = out / "exp073.jsonl"
    champ = load_champion(); bench = SolverLadderBenchmark()

    def champ_out(obs):
        with torch.no_grad():
            lg, v = champ(torch.from_numpy(obs))
        return lg, v
    test_obs = make_positions(2000, 424244, champ)
    keys = position_keys(test_obs)
    test_pics = render_batch(test_obs, np.random.default_rng(5), VK)
    tl, tv = champ_out(test_obs)
    legal = torch.from_numpy(test_obs.sum(1)[:, 0, :] == 0)       # top row empty = column playable
    for size in sizes:
        for seed in seeds:
            t0 = time.time()
            tr = make_positions(size, seed * 1000 + size, champ, exclude=keys)
            pics = torch.from_numpy(render_batch(tr, np.random.default_rng(seed), VK))
            tlg, tvl = champ_out(tr)
            tgt = F.softmax(tlg, 1)
            torch.manual_seed(seed)
            net = PicturePolicy(champ)
            passes = max(30000, 15 * size)
            bs = 64; steps = passes // bs
            opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=2e-3)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
            g = torch.Generator().manual_seed(seed)
            net.train()
            for s in range(steps):
                idx = torch.randint(0, size, (min(bs, size),), generator=g)
                lg, v = net(pics[idx])
                loss = F.kl_div(F.log_softmax(lg, 1), tgt[idx], reduction="batchmean") + F.mse_loss(v, tvl[idx])
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            net.eval()
            with torch.no_grad():
                lg, v = net(torch.from_numpy(test_pics))
            m = torch.where(legal, lg, torch.full_like(lg, -1e9)).argmax(1)
            mc = torch.where(legal, tl, torch.full_like(tl, -1e9)).argmax(1)
            agree = float((m == mc).float().mean())
            vmae = float((v - tv).abs().mean())
            rng = np.random.default_rng(seed)

            def q(obs):
                with torch.no_grad():
                    lg, _ = net(torch.from_numpy(render(obs, sample_view(rng, **VK), rng))[None, None])
                return lg.squeeze(0).numpy()
            res = bench.score(q)
            rec = dict(size=size, seed=seed, trainable_weights=net.trainable_params(), agree_with_champion=agree,
                       value_abs_error=vmae, pair_score=res.score, per_rung=res.detail["per_rung"],
                       seconds=time.time() - t0)
            print(json.dumps(rec), flush=True)
            with resfile.open("a") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    r = sub.add_parser("run"); r.add_argument("--out", type=Path, required=True)
    r.add_argument("--sizes", default="300,1000,3000"); r.add_argument("--seeds", default="7201")
    a = ap.parse_args()
    register() if a.cmd == "register" else run(a.out, [int(x) for x in a.sizes.split(",")], [int(x) for x in a.seeds.split(",")])
