"""One-off patch that adds the mixed-lessons mode (ml_...) to experiments/games_run.py in the games working copy."""
p = '/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/experiments/games_run.py'
s = open(p).read()

REPAIR = '''def repair_steps(trainer, n_steps: int, rng) -> dict:
    """Mixed lessons for games. Each step is ONE optimiser step on a joint loss: a normal
    Connect Four batch from the replay buffer, plus a batch of the small-game positions the
    network currently gets wrong, with the exact solver's answer as target (move target:
    equal weight on every move that keeps the perfect-play result; value target: the
    perfect-play result for the player to move)."""
    import random
    import torch.nn.functional as F
    from games import Game, Yardstick
    if "small" not in _YARD:
        _YARD["small"] = Yardstick(Game("d44k3", 4, 4, 3, True))
    y = _YARD["small"]
    net = trainer.net
    p = y.player
    me = (y.boards == p[:, None]).astype(np.float32)
    them = ((y.boards != 0) & (y.boards != p[:, None])).astype(np.float32)
    X = torch.from_numpy(np.stack([me, them], 1).reshape(-1, 2, 4, 4))
    good = torch.from_numpy(y.good.astype(np.float32))
    tgt = good / good.sum(1, keepdim=True)
    best = torch.from_numpy(y.best.astype(np.float32))
    legal = torch.from_numpy(y.legal)
    net.eval()
    with torch.inference_mode():
        lg, _ = net(X)
    lg = lg.numpy().copy()
    lg[~y.legal] = -1e9
    wrong = np.nonzero(~y.good[np.arange(y.N), lg.argmax(1)])[0]
    if len(wrong) == 0:
        return {"wrong": 0}
    net.train()
    for _ in range(n_steps):
        idx = torch.from_numpy(rng.choice(wrong, size=64, replace=len(wrong) < 64))
        lgs, vs = net(X[idx])
        lgs = lgs.masked_fill(~legal[idx], -1e9)
        loss = -(tgt[idx] * F.log_softmax(lgs, 1)).sum(1).mean() + F.mse_loss(vs, best[idx])
        if len(trainer.buffer) >= trainer.cfg.batch_size:
            batch = random.sample(trainer.buffer, trainer.cfg.batch_size)
            obs = torch.from_numpy(np.stack([b[0] for b in batch])).float()
            tp = torch.from_numpy(np.stack([b[1] for b in batch])).float()
            tv = torch.tensor([b[2] for b in batch], dtype=torch.float32)
            lc, vc = net(obs)
            loss = loss - (tp * F.log_softmax(lc, 1)).sum(1).mean() + F.mse_loss(vc, tv)
        trainer.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        trainer.optimizer.step()
    trainer._look_cache.clear()
    return {"wrong": int(len(wrong))}


def play_cycle('''
assert 'def play_cycle(' in s
s = s.replace('def play_cycle(', REPAIR, 1)
s = s.replace("import torch  # noqa: E402\n", "import torch  # noqa: E402\nimport torch.nn as nn  # noqa: E402\n", 1)

s = s.replace('''    trainers = {}
    for g in''', '''    ml = None   # mixed lessons: ml_<c4 games per cycle>_<trigger %>_<target %>_<steps per block>_<max blocks>
    if steps[0][0].startswith("ml_"):
        _, n_c4, trig, targ, nst, nchk = steps[0][0].split("_")
        ml = dict(n_c4=int(n_c4), trig=int(trig) / 100, targ=int(targ) / 100, nst=int(nst), nchk=int(nchk))
    rng = np.random.default_rng(a.seed)
    trainers = {}
    for g in''', 1)

s = s.replace('''        if mix:
            n_c4, n_small = mix''', '''        if ml:
            # a Connect Four cycle, then test the small game exactly; only if it slipped below
            # the trigger, spend blocks of joint steps, testing again after each block
            play_cycle(trainers["c4"], ml["n_c4"], a.workers)
            progress["total_games"]["c4"] += ml["n_c4"]
            progress["games_in_step"] += ml["n_c4"]
            ex_before = exact_score(trainers["small"].net)["exact"]
            blocks = 0
            ex = ex_before
            while (ex < ml["trig"]) if blocks == 0 else (ex < ml["targ"] and blocks < ml["nchk"]):
                repair_steps(trainers["c4"], ml["nst"], rng)
                blocks += 1
                progress["repair_steps"] = progress.get("repair_steps", 0) + ml["nst"]
                ex = exact_score(trainers["small"].net)["exact"]
            ml_info = {"exact_before_repair": round(ex_before, 4), "repair_blocks": blocks,
                       "repair_steps_total": progress.get("repair_steps", 0)}
            scored_games = ["c4"]
        elif mix:
            n_c4, n_small = mix''', 1)

s = s.replace('''        row = {"cycle_seconds": round(time.time() - t0, 1)}''', '''        row = {"cycle_seconds": round(time.time() - t0, 1)}
        if ml:
            row.update(ml_info)''', 1)
s = s.replace('(game == "c4" or game.startswith("mix_"))', '(game == "c4" or game.startswith(("mix_", "ml_")))')
open(p, 'w').write(s)
print("patched")
