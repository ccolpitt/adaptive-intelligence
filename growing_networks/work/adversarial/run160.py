"""exp-160: four small games (tic-tac-toe, 3x4 three in a row, 4x4 three in a row, 4x4 four in a row), one network,
under different ways of ordering the games. usage: run160.py SEED MODE [OUTDIR]
MODE = alone | fixed | spaced | rr | chooser
Target 0.90 exact score for every game at the same time. A block = 320 self-play games on one game.
  alone    a separate network per game, each to 0.90 (cap 20,000 games); games added up.
  fixed    one network, games in order small to large, each to 0.90 (cap 20,000 games each), never revisited.
  spaced   as fixed, plus each learned game is played one block again when it falls due: first due 4 blocks after it
           was learned, the gap then doubles at every revisit (4, 8, 16 ... blocks). When the last game is learned,
           any game below 0.90 gets blocks (lowest first) until all four are at 0.90 at once (cap 40,000 games).
  rr       interleaving: one block on each game in turn, small to large, skipping a game that is already at 0.90
           (cap 40,000 games).
  chooser  the round-twelve chooser (a game that had reached 0.90 and fell below 0.88 is revisited first, else the
           game whose own score rose most in its last block among those below 0.90), cap 40,000 games.
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/gamesmix")
from mixlib import *

seed, mode = int(sys.argv[1]), sys.argv[2]
out = Path(sys.argv[3] if len(sys.argv) > 3 else "/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/adversarial/runs/exp160")
out.mkdir(parents=True, exist_ok=True)
f = out / f"{mode}-s{seed}.json"
if f.exists():
    print("done already", f); sys.exit()
NAMES = ["ttt", "d43k3", "d44k3", "d44k4"]
T, CAP = 0.90, 40000
t0 = time.time()
rec = dict(seed=seed, mode=mode)


def lr_for(L, total=20000):
    for gr in L.opt.param_groups:
        gr["lr"] = L.lr * max(0.05, 1 - L.games / total)


if mode == "alone":
    rec["games"] = {}
    for gi, name in enumerate(NAMES):
        torch.manual_seed(seed + gi)
        L = Learner(game(name), MixNet(), yard(name), seed=seed + gi)
        r = play2(L, 20000, stop_at=T, decay_total=20000)
        rec["games"][name] = dict(cross=r["cross"], games=r["games"], rows=r["rows"], final=r["final"], work=r["work"])
    xs = [rec["games"][n]["cross"].get("0.9") for n in NAMES]
    rec["all_games"] = None if any(x is None for x in xs) else sum(x[0] for x in xs)
    rec["all_rows"] = None if any(x is None for x in xs) else sum(x[1] for x in xs)
    rec["all_work"] = None if any(x is None for x in xs) else sum(x[2] for x in xs)
else:
    torch.manual_seed(seed)
    net = MixNet()
    Ls = {n: Learner(game(n), net, yard(n), seed=seed + i) for i, n in enumerate(NAMES)}
    sc = {n: Ls[n].score(count=False) for n in NAMES}
    peak = dict(sc)
    first90 = {}
    total, blocks, picks = 0, 0, []
    revisits = 0

    def block(n):
        global sc, total, blocks
        L = Ls[n]
        before = sc[n]
        for _ in range(10):
            L.selfplay_round()
        lr_for(L)
        total += 320; blocks += 1
        sc = {m: Ls[m].score(count=False) for m in NAMES}
        for m in NAMES:
            peak[m] = max(peak[m], sc[m])
            if sc[m] >= T and m not in first90:
                first90[m] = total
        picks.append(n)
        return sc[n] - before

    done = False
    if mode in ("fixed", "spaced"):
        due = {}; gap = {}
        for n in NAMES:
            while sc[n] < T and Ls[n].games < 20000 and total < CAP:
                if mode == "spaced":
                    ripe = [m for m in due if due[m] <= blocks]
                    if ripe:
                        m = min(ripe, key=lambda k: due[k]); block(m); revisits += 1
                        gap[m] *= 2; due[m] = blocks + gap[m]
                        continue
                block(n)
            if mode == "spaced":
                due[n] = blocks + 4; gap[n] = 4
            if all(sc[m] >= T for m in NAMES):
                done = True; break
        if mode == "spaced":
            while not all(sc[m] >= T for m in NAMES) and total < CAP:
                m = min(NAMES, key=lambda k: sc[k]); block(m); revisits += 1
        done = all(sc[m] >= T for m in NAMES)
    elif mode == "rr":
        while not all(sc[m] >= T for m in NAMES) and total < CAP:
            for n in NAMES:
                if sc[n] < T and total < CAP:
                    block(n)
        done = all(sc[m] >= T for m in NAMES)
    elif mode == "chooser":
        gain = {n: 1.0 for n in NAMES}; reached = {n: False for n in NAMES}; played = set()
        while total < CAP:
            slipped = [n for n in NAMES if reached[n] and sc[n] < T - 0.02 and Ls[n].games < 20000]
            open_ = [n for n in NAMES if sc[n] < T and Ls[n].games < 20000]
            if slipped:
                n = max(slipped, key=lambda m: T - sc[m]); revisits += 1
            elif open_:
                n = max(open_, key=lambda m: (gain[m], -NAMES.index(m)))
            else:
                break
            d = block(n)
            gain[n] = d if n not in played else 0.5 * gain[n] + 0.5 * d
            played.add(n)
            for m in NAMES:
                reached[m] = reached[m] or sc[m] >= T
            if all(sc[m] >= T for m in NAMES):
                break
        done = all(sc[m] >= T for m in NAMES)
    rec["all_games"] = total if done else None
    rec["total_games"] = total
    rec["revisits"] = revisits
    rec["first90"] = first90
    rec["final_scores"] = sc
    rec["peak_scores"] = peak
    rec["max_fall"] = max(peak[n] - sc[n] for n in NAMES)
    rec["picks"] = picks
    rec["all_rows"] = sum(Ls[n].rows_train for n in NAMES) if done else None
    rec["all_work"] = sum(Ls[n].work for n in NAMES) if done else None
rec["seconds"] = round(time.time() - t0)
f.write_text(json.dumps(rec))
print(mode, seed, {k: rec.get(k) for k in ("all_games", "total_games", "revisits", "final_scores", "seconds")}, flush=True)
