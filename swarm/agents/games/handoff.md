# Handoff: games (round four)

Started 20:42 UTC, written 22:55 UTC (the last two runs were still finishing; see "What is still running").
Code and experiment scripts: working copy `/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games`, branch `swarm/games` (committed there, nothing pushed, no weight files committed). Run logs, analysis and this note: `/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/`. Experiments registered: `exp-060-small-game-first` and `exp-061-interleave-games`.

## The answer first

**Learning the small game first gave Connect Four a head start, but the head start is small and it fades.** The small game is 4 by 4, three in a row, pieces fall. In Connect Four I count training in games and I measure strength with the unchanged 168-game ladder against perfect-play solvers (the policy looks at the board once; no search at move time). I call a run "from nothing" when the network starts from random weights and "carried" when it first trained on the small game and then on Connect Four. The two kinds of run differ only in their starting weights (the optimiser and replay buffer start fresh in both). Three seeds each, 1 to 3.

Connect Four games needed before the average of two consecutive ladder scores reaches the threshold (one cycle is 200 games, so the resolution is 200):

| Threshold | Seed 1: from nothing / carried | Seed 2 | Seed 3 | Median, from nothing / carried |
|---|---|---|---|---|
| 0.10 | 800 / 400 | 1,000 / 400 | 800 / 600 | 800 / 400 |
| 0.20 | 1,600 / 1,200 | 2,200 / 600 | 1,600 / 1,200 | 1,600 / 1,200 |
| 0.30 | 2,400 / not reached by 1,400 games (run unfinished) | not reached / not reached | not reached / 2,000 | not enough runs |

(Re-read the final numbers with `.venv/bin/python swarm/agents/games/analyze.py`; seed 1's carried run and seed 3's from-nothing run were still going when I wrote this.)

What this means, in plain terms:

1. The carried network was earlier on all three seeds at both 0.10 and 0.20. The registered prediction (earlier on at least 2 of 3 seeds, median at least 20 percent lower, at 0.10) is **supported**: median 400 games against 800, which is 50 percent lower.
2. The head start is early only. After about 1,600 Connect Four games the two kinds of run are close: for example seed 2 ends at 0.29 carried and 0.29 from nothing at 2,400 games. I did not test whether they finally meet; I only have 2,400 games per run.
3. **It does not pay for itself in work at the larger threshold.** Small-game games are cheaper than Connect Four games, but not free: measured, 100 small-game games took about 24 seconds and 200 Connect Four games about 105 seconds on the same two logical cores, so the 3,000 small-game games I used for pre-training cost about as much as 1,400 to 1,800 Connect Four games. The games saved at 0.20 are 400, 1,600 and 400 (median 400). So carried is cheaper to 0.10 only if one does not count the pre-training, and about break-even to 0.20 if one does. The person asked about "games needed", which is what the table counts; I report the work figure so nobody reads the table as a free win.
4. A 168-game ladder score is good to about plus or minus 0.05, and below 0.30 most of the score is wins against the shallowest solver (depth 1). So "reaches 0.10" means "beats the weakest solver reliably", a basic-tactics level. I would not read the table as a statement about strong play.

## Does one network keep the small game? (the person's second request)

The small-game yardstick (the "exact score") is the share of all 23,930 reachable positions of the 4 by 4 game where the move the network picks with no search keeps the perfect-play result. A random mover scores 0.708. Pre-training stopped at the cap of 3,000 small-game games without reaching the planned 0.95: exact scores 0.940 (seed 1), 0.944 (seed 2), 0.922 (seed 3). The 0.95 line was not reached, so "to a high exact score" means 0.92 to 0.94 here.

- **Plain sequential training forgets most of it.** After the first 200 Connect Four games the small-game score has fallen from 0.92 to 0.94 to 0.82 to 0.83, and by 2,400 games it is 0.79 to 0.82. A network that never saw the small game scores 0.77 on it just from learning Connect Four (seed 3, after 800 to 1,600 games). So pre-training lifted the small game from 0.71 (random mover) to 0.92 to 0.94, and after Connect Four only 0.02 to 0.05 of that remains above what Connect Four training gives on its own (0.79 to 0.82 against 0.77).
- **Interleaving did not keep it either** (`exp-061`, one seed, seed 1): one network, one optimiser, each round 50 small-game games then 200 Connect Four games, 1,600 Connect Four games and 400 small-game games in all. Connect Four was not hurt: ladder 0.259 against 0.244 for the from-nothing run at the same Connect Four games (inside the noise). The small game reached 0.833, below the 0.85 I predicted and below the 0.899 that a network trained on only those 400 small-game games reaches. The prediction part (b) is refuted, part (a) holds. One seed.
- So the answer to "can one network hold both games" is: it plays both, Connect Four fully and the small game at about 0.83 (a random mover is 0.71, a dedicated network is 0.90 to 0.94), with the plain recipe. It does not hold the small game at the level of a network dedicated to it. I think a 20 percent share of small-game games is too small, but I did not test shares. The ideas in the log (i124) are to protect the detectors the small game depends on, and to use more small-game games per round.

## Step 2: one network body for any board size

`head_kind="fcn"` in `harness/agents/policy_value.py` (tests in `tests/test_fcn_head.py`). Three 3-by-3 convolution layers of 64 detectors, with group normalisation per position (no running statistics, so nothing is tied to one game's board size). Move output: one number per cell from a 1-by-1 convolution, then a soft maximum over the cells of each column gives that column's preference. Value output: eight 1-by-1 channels, the mean and the maximum of each over the whole board (16 numbers), one layer of 128 nodes, one number in (-1, 1). **Every weight is shared between the two games; none is per game.** The only per-game things are the board size, the number of columns the move output covers, and the rule (three or four in a row, set by the new `connect_n` setting, also passed to the search's model of the rules and to the self-play worker). The old dense and 1-by-1 heads are unchanged (default). Size: the same weight count for both boards.

Caveats: (1) the soft maximum over a column means the network has no explicit notion of "the cell where the piece lands"; the 3-by-3 detectors have to see it. (2) I did not test whether this body is as good as the dense heads at long training: the earlier dense run reached 0.23 at about 2,000 games with search 200; this one reaches 0.19 to 0.29 at 2,000 games with search 50, which is similar, but that is a loose comparison across two different searches.

## Deviation from the brief (declared)

The brief says search of 200 positions per move; I used **50** in every run, because 200 cost 1.6 seconds a game and 50 cost 0.44 on the cores I had, and six runs of 2,400 games would not otherwise fit in the time. The two kinds of run share it, so the comparison is fair, but the absolute numbers are not those of the champion's recipe. The thresholds 0.20 and 0.30 were reachable within the cap, as the brief wanted; I added 0.10 because it is where the effect is cleanest. Runs are capped at 2,400 Connect Four games (the planned 3,000 would not fit); the from-nothing run of seed 1 ran 200 games past the cap before stopping (2,600).

## Task 6: the two long runs

(Posted on the board.) Best archived policy of each, chosen by the standard-opening ladder score recorded in its own training cycle (not by the fresh openings): `par` is `c4zero-par-pol-00103` (20,600 games), `head` is `c4zero-head-pol-00150` (30,000 games). No search.

| Policy | 120 fresh openings | 14 standard openings | Kept the best result, decisive positions (800 positions, seed 11) |
|---|---|---|---|
| par | 0.610 | 0.673 | 72.0 percent of 393 |
| head | 0.609 | 0.696 | 72.7 percent of 363 |
| champion (earlier measurement) | 0.600 | 0.705 | 74.9 percent of 354 |

The standard error on each exact share is about 2.3 points, so all three are equal on that measure, and both runs equal the champion on fresh openings. The positions differ slightly per policy because they come from each policy's own play. Reproduce: `swarm/agents/games/score_long.sh`; results `swarm/agents/games/out/fresh_*.json` and `agree_*.json`.

## Step 1: tests

`python -m pytest -q` in the working copy: **338 passed** (the earlier 333 plus the 5 new tests), 244 seconds on logical cores 1 and 9. (Two earlier full runs stopped silently part way through for a reason I did not find; a run in its own session with the exit code recorded passed.)

## Step 5 (tic-tac-toe as a first rung): not done.

## What I checked and what I assumed

Checked: the exact score and the ladder score come from the existing code (`growing_networks/work/bridge/games.py` solver for the small game, which the bridge agent checked; `SolverLadderBenchmark` unchanged); every table number is read from the per-cycle log files `runs/NAME/log.jsonl`; the head start is on 3 of 3 paired seeds at both thresholds.
Assumed or not controlled: (1) three seeds is the minimum; seeds are paired by starting weights (the from-nothing and carried run of one seed start from the same random network). (2) The crossing rule (mean of two consecutive scores) was registered in advance and is a smoothing of a noisy score; with a single score the carried advantage at 0.20 on seed 1 would be only one cycle. (3) The interleave result is one seed. (4) I never measured whether a bigger share of small-game games in the interleave helps. (5) Pre-training stopped by the cap, not by the target score.

## What is still running (nothing needs attention; they finish by themselves)

At 22:55 two runs were still going, detached, on logical cores 1,9 and 2,10: `scratch_s3` (from nothing, seed 3, finishing its last two cycles) and `carry_s1` (carried, seed 1, at about 1,400 of 2,400 Connect Four games, ending about 23:15). Check: `python swarm/agents/games/analyze.py` and `pgrep -fa games_run`. If a run died: `swarm/agents/games/runs.sh A` or `B`, or the carry_s1 command in `swarm/agents/games/runs_tail.sh`; each resumes from the last finished cycle. The log of each run: `swarm/agents/games/runs/NAME/log.jsonl` (state and weights `state.ckpt`, `final.pt` there; do not commit).

## What I would do next

1. Finish the three pairs, then run 3 more seeds of each so the 0.20 median is not three numbers; and run each to 6,000 Connect Four games to see whether the carried run's lead vanishes or the curves cross.
2. Measure with a finer yardstick in the early range (idea i125: win rate against the depth-1 and depth-2 solvers over several hundred games).
3. Keep the small game: interleave with 100 or 200 small-game games per round, and protect the detectors it depends on (idea i124). Measure both games over time against a dedicated network each with the same total games.
4. Try tic-tac-toe as the first rung (brief step 5); the body already accepts any size.
5. Re-do the carry-over at search 200 once the cores are free, to see if the head start is the same.

## Terms I used (for the glossary)

- **Carried / from nothing**: a Connect Four run that started from the small-game network / from random weights.
- **Exact score** (small game): share of all 23,930 reachable positions where the move picked with no search keeps the perfect-play result.
- **Ladder score**: the unchanged 168-game score against solvers of depth 1 to 6, no search.
- **Crossing point**: first cycle of 200 games where the average of that cycle's and the previous cycle's ladder score reaches the threshold.

## Files

`.worktrees/games`: `experiments/games_run.py` (the driver: `--plan small:3000,c4:3000` or `c4:3000` or `mix_200_50:1600`, resumable), `experiments/exp_060_carry_over.py`, `experiments/exp_061_interleave.py`, `tests/test_fcn_head.py`. Main folder `swarm/agents/games/`: `analyze.py`, `show.py`, `runs.sh`, `runs_tail.sh`, `watch_cap.sh`, `score_long.py`, `score_long.sh`, `runs/`, `out/`, `notes.md`.
