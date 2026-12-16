"""exp-142: four games, one network. usage: run_multi.py SEED MODE [OUTDIR]
MODE = alone | fixed090 | fixed095 | chooser090 | chooser095

Games (in the small-to-large order used by `fixed`): ttt (tic-tac-toe), d43k3 (3 rows x 4 columns, three in a row),
d44k3 (4x4, three in a row), d44k4 (4x4, four in a row); pieces fall except in ttt. Score of a game = exact score.
  alone     each game learned from nothing in its own network until 0.95 (cap 20,000 games); games added up.
  fixed T   one network; each game in turn until its score >= T (cap 20,000 games each); no revisits; the number
            of games in all counts only if all four scores are >= T at the end.
  chooser T one network; rule (part of the program, runs by itself): play a block of 320 games on one game, then
            score all four. A game that had reached T and has since fallen below T - 0.02 is revisited first (largest
            fall first); otherwise the game with the largest rise of its own score in its last block (a game not yet
            played counts as rising by 1) among games below T. Stop when all four are >= T at once (cap 80,000 games).
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from mixlib import *

seed, mode = int(sys.argv[1]), sys.argv[2]
out = Path(sys.argv[3] if len(sys.argv) > 3 else "/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/runs12/exp142")
out.mkdir(parents=True, exist_ok=True)
f = out / f"{mode}-s{seed}.json"
if f.exists():
    print("done already", f); sys.exit()
NAMES = ["ttt", "d43k3", "d44k3", "d44k4"]
t0 = time.time()
rec = dict(seed=seed, mode=mode)


def lr_for(L, total=20000):
    for gr in L.opt.param_groups:
        gr["lr"] = L.lr * max(0.05, 1 - L.games / total)


if mode == "alone":
    rec["games"] = {}
    for gi, name in enumerate(NAMES):
        torch.manual_seed(seed + gi)
        net = MixNet()
        L = Learner(game(name), net, yard(name), seed=seed + gi)
        r = play2(L, 20000, stop_at=0.95, decay_total=20000)
        rec["games"][name] = dict(cross=r["cross"], games=r["games"], rows=r["rows"], final=r["final"], work=r["work"])
    for T in ("0.9", "0.95"):
        xs = [rec["games"][n]["cross"].get(T) for n in NAMES]
        rec["all_" + T] = None if any(x is None for x in xs) else sum(x[0] for x in xs)
        rec["rows_" + T] = None if any(x is None for x in xs) else sum(x[1] for x in xs)
else:
    wide = mode.endswith("w")
    base = mode[:-1] if wide else mode
    kind, T = base[:-3], int(base[-3:]) / 100.0
    torch.manual_seed(seed)
    net = MixNet(C=32, H=64) if wide else MixNet()
    Ls = {n: Learner(game(n), net, yard(n), seed=seed + i) for i, n in enumerate(NAMES)}
    ys = {n: Ls[n] for n in NAMES}
    sc = {n: Ls[n].score(count=False) for n in NAMES}
    rec["start_scores"] = dict(sc)
    total, trace = 0, []
    peak = dict(sc)
    if kind == "fixed":
        for n in NAMES:
            L = Ls[n]
            while sc[n] < T and L.games < 20000:
                for _ in range(10):
                    L.selfplay_round()
                lr_for(L)
                total += 320
                sc = {m: Ls[m].score(count=False) for m in NAMES}
                peak = {m: max(peak[m], sc[m]) for m in NAMES}
            trace.append((n, total, dict(sc)))
        ok = all(sc[n] >= T for n in NAMES)
        rec["games_all_four"] = total if ok else None
    else:
        gain = {n: 1.0 for n in NAMES}
        reached = {n: False for n in NAMES}
        picks = []
        played = set()
        revisits = 0
        score_work = 0
        rec["games_all_four"] = None
        while total < 80000:
            slipped = [n for n in NAMES if reached[n] and sc[n] < T - 0.02 and Ls[n].games < 20000]
            open_ = [n for n in NAMES if sc[n] < T and Ls[n].games < 20000]
            if slipped:
                n = max(slipped, key=lambda m: T - sc[m]); revisits += 1
            elif open_:
                n = max(open_, key=lambda m: (gain[m], -NAMES.index(m)))
            else:
                break  # all four reached T, or the rest have used their 20,000 games
            L = Ls[n]
            before = sc[n]
            for _ in range(10):
                L.selfplay_round()
            lr_for(L)
            total += 320
            sc = {m: Ls[m].score(count=False) for m in NAMES}
            score_work += sum(Ls[m].y.N * Ls[m].g.M for m in NAMES)
            gain[n] = (sc[n] - before) if n not in played else 0.5 * gain[n] + 0.5 * (sc[n] - before)
            played.add(n)
            for m in NAMES:
                reached[m] = reached[m] or sc[m] >= T
            peak = {m: max(peak[m], sc[m]) for m in NAMES}
            picks.append(n)
            if all(sc[m] >= T for m in NAMES):
                rec["games_all_four"] = total
                break
        rec["revisits"] = revisits
        rec["picks"] = picks
        rec["score_rows_uncounted_in_games"] = score_work
        trace = None
    rec["final_scores"] = sc
    rec["peak_scores"] = peak
    rec["games_played"] = {n: Ls[n].games for n in NAMES}
    rec["total_games"] = total
    rec["rows"] = sum(Ls[n].rows_train for n in NAMES)
    rec["work"] = sum(Ls[n].work for n in NAMES)
    if trace:
        rec["stage_trace"] = trace
rec["seconds"] = round(time.time() - t0)
f.write_text(json.dumps(rec))
print(json.dumps(rec)[:1500])
