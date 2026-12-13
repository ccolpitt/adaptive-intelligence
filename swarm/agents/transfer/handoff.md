# Handoff: transfer (round ten)

Started 21:21 UTC, stopped 23:2x UTC on 13 December 2026. Nothing is running. Code (committed on branch `swarm/games`): `.worktrees/games/growing_networks/work/transfer/` (`tlib.py` network and learner, `run_jobs.py` all runs, `register_all.py`, `analyze.py`). Per-run files and weights (not in git): `swarm/agents/transfer/runs/`. Full tables: `swarm/agents/transfer/out/analysis.txt`. Picture: `swarm/agents/transfer/out/transfer_curves.png`. Experiments `exp-120` to `exp-125` are registered and reported.

## The plain answer

**Yes, we saw transfer between games, but it is narrow.** A network that has learned one small game and is then given a second, closely related game starts the second game already playing it well, and reaches an exact score of 0.95 in a few hundred games where a network from nothing needs about 6,000 (range between six runs 4,500 to 9,600). The gain is real: it is far outside the spread between runs, and the control where the first game's winner is decided at random gives no gain (so it is not a head start from training for a while).

- **How large.** Tic-tac-toe then 4 by 4 three-in-a-row with falling pieces: 640 games to 0.95 (range 320 to 960) against 5,920 (4,480 to 9,600) from nothing. A smaller board then a larger one, same rule: 320 games (320 to 320) against 5,920. 4 by 4 then 4 by 5: 320 (320 to 320) against 4,320 (2,240 to 5,120). Most of this is already there before any game on the second game is played: the carried network scores 0.92 to 0.97 on the second game untouched.
- **Where it does not appear.** Going from three-in-a-row to four-in-a-row on the same 4 by 4 board: the carried network scores only 0.81 untouched, and reaches 0.90 in 6,240 games (3,200 to 7,040) against 6,880 (5,120 to 10,560) from nothing. That difference lies inside the spread, so we report no transfer. A different rule for winning does not carry, a different board size or free versus falling placement does.
- **How long it lasts.** The lead is a head start in games, not a higher ceiling. After 20,000 games the scores are almost the same (second game 0.987 against 0.980 from nothing, ranges 0.985 to 0.988 and 0.973 to 0.986). The lead is gone from about 10,000 games on in the plots: all lines have joined above 0.97.
- **Counting the first game.** Looking at the second game alone, with the first game's cost added, there is no saving for tic-tac-toe then 4 by 4 (11,840 games in all, range 8,640 to 14,720, against 5,920 from nothing). For 3 by 4 then 4 by 4 it is 4,800 (3,520 to 7,680) against 5,920 (4,480 to 9,600): a median saving that lies inside the spread, so not reported as real. The saving shows only if both games must be learned by one network: then one network costs 0.42 to 0.74 times as many games as learning each game separately from nothing (tables below), but only when the network also keeps the first game (see "does the first game survive").
- **What it depends on.** The two games must share the winning rule (how many in a row). Carrying everything works best. With the first game only partly carried, the first two convolution layers hold most of the gain; only carrying the output layers gives about half.

## How the measurements were made (so the numbers can be read)

- **Network.** Three layers of small pattern detectors that slide over the board (3 by 3 convolutions, 16 channels), then the average and the largest value of each channel over all board cells, then one hidden layer of 32 units and one output. None of the weights depend on board size, so any game's board can be fed to the same weights. It outputs the value of the position after a move, for the player who moved. (The earlier bridge network had a board-size-dependent output layer; this is why the cross-size pairs could be run at all.)
- **Learning.** Self-play: the network plays itself, 32 games per round, picking the move whose resulting position it values highest (random move with probability 0.7, no look-ahead search), and trains on the exact result of finished games and on its own next-move values for earlier positions. One game = one finished game of self-play.
- **Score ("exact score").** The share of positions where the move the network picks keeps the best result that perfect play still allows; every game here was solved completely. Games with more than 20,000 positions are scored on a fixed random sample of 20,000. Scored every 320 games, so "games to reach 0.95" has a resolution of 320 and a value of 320 means "already there at the first check".
- **Games.** `ttt` 3 by 3, 3 in a row, free placement; `d43k3` 3 rows by 4 columns, 3 in a row, pieces fall; `d44k3` 4 by 4; `d45k3` 4 rows by 5 columns; `d44k4` 4 by 4, 4 in a row (a draw with perfect play; the slowest to learn). The 4 by 5 four-in-a-row game was dropped: its solver took too much memory in the time.
- **First game.** The network is trained on it until its exact score reaches 0.95 (cap 20,000 games), then its weights are copied (all layers unless stated) and trained on the second game for 20,000 games with a fresh optimiser. "From nothing" uses the same seed and settings without copying.
- **Runs.** Six runs per arm (seeds 0 to 5). Figures are the median with the lowest to highest run in brackets. "6/6 never" means no run reached the score within 20,000 games. I treat a difference as real only when the ranges do not overlap or the median gap is much larger than either range; with six runs this is a judgment, not a test.

## Tables (games played on the second game; median, range over six runs)

From nothing (`exp-120`, yardstick):

| Game learned from nothing | to 0.80 | to 0.90 | to 0.95 | to 0.97 |
|---|---|---|---|---|
| tic-tac-toe | 1,440 (1,280-1,920) | 4,160 (3,200-5,440) | 8,160 (7,360-12,480) | 12,000 (10,560-20,160) |
| 3x4, 3 in a row, falling | 320 (320-320) | 1,920 (1,600-2,880) | 5,120 (4,480-8,000) | 7,360 (6,080-10,240) |
| 4x4, 3 in a row, falling | 320 (320-320) | 2,400 (1,600-5,440) | 5,920 (4,480-9,600) | 10,240 (7,680-16,320) |
| 4x5, 3 in a row, falling | 320 (320-640) | 1,920 (1,280-2,880) | 4,320 (2,240-5,120) | 6,720 (4,800-10,880) |
| 4x4, 4 in a row, falling | 640 (320-640) | 6,880 (5,120-10,560) | 4 of 6 never; others 15,680 | none reached |

Pairs (`exp-121`; first game learned to 0.95 beforehand; games on the second game; last column: score on the second game before playing it at all):

| First game, then second game | to 0.90 | to 0.95 | to 0.97 | score before playing |
|---|---|---|---|---|
| 3x4 then 4x4 (board size only) | 320 (320-320) | 320 (320-320) | 2,880 (960-4,800) | 0.945 (0.939-0.957) |
| 4x4 then 4x5 (board size only) | 320 (320-320) | 320 (320-320) | 640 (320-1,600) | 0.969 (0.963-0.972) |
| tic-tac-toe then 4x4 (free to falling) | 320 (320-320) | 640 (320-960) | 4,480 (3,200-6,080) | 0.921 (0.910-0.940) |
| tic-tac-toe then 3x4 | 320 (320-320) | 640 (320-640) | 2,080 (1,600-2,560) | 0.936 (0.933-0.949) |
| 4x4 3-in-a-row then 4x4 4-in-a-row (rule) | 6,240 (3,200-7,040) | 3 of 6 never | none reached | 0.810 (0.770-0.822) |
| 4x4 3-in-a-row twice (upper limit) | 320 (320-320) | 320 (320-640) | 4,160 (2,240-5,120) | 0.952 (0.950-0.954) |
| 4x4 4-in-a-row twice | 320 (320-320) | 5,280 (960-12,800) | 5 of 6 never | 0.947 (0.915-0.951) |

Counting the first game too (games on both, to 0.95 on the second game): tic-tac-toe then 4x4 11,840 (8,640-14,720) against 5,920 for the 4x4 alone; 3x4 then 4x4 4,800 (3,520-7,680) against 5,920 (4,480-9,600); 4x4 then 4x5 5,760 (3,840-8,000) against 4,320 (2,240-5,120). One network against two separate networks, each to 0.95 (first-game cost is the same on both sides): tic-tac-toe then 4x4 11,840 against 19,040 (ratio 0.62); 3x4 then 4x4 0.42; 4x4 then 4x5 0.61; tic-tac-toe then 3x4 0.74.

Random-winner control (`exp-122`; first game played for as many games as the real first game used, winner decided by a coin flip; games on the second game):

| Arm | to 0.90 | to 0.95 | score before playing |
|---|---|---|---|
| tic-tac-toe (random winner) then 4x4 | 2,240 (1,280-5,760) | 6,560 (3,200-12,160) | 0.686 (0.675-0.732) |
| tic-tac-toe (real) then 4x4 | 320 (320-320) | 640 (320-960) | 0.921 |
| 3x4 (random winner) then 4x4 | 2,080 (1,600-3,520) | 5,440 (4,160-10,240) | 0.696 (0.664-0.759) |
| 4x4 3-in-a-row (random winner) then 4 in a row | 1 of 6 never; others 10,240 | none reached | 0.767 (0.767-0.775) |
| from nothing, 4x4 / 4 in a row | 2,400 / 6,880 | 5,920 / 4 of 6 never | |

The random-winner arms are no faster than from nothing and the last one is slower, so the gain from a real first game is not a head start.

Which part carries (`exp-123`; games to 0.95 on 4x4 after tic-tac-toe; from nothing 5,920 (4,480-9,600)): everything copied 640 (320-960); first conv layer only 4,480 (3,520-6,720, no gain); first two conv layers 1,600 (1,280-3,840); all three conv layers 960 (640-1,280); output layers only 3,680 (1,920-4,480, partial); everything copied with first two conv layers locked 800 (320-1,600); with output layers locked 800 (320-1,920); with all three conv layers locked never (score stays 0.93 after 20,000 games, below from nothing's 0.98). So the convolution layers hold most of the gain, a locked body hurts, locking only the first two layers costs nothing. On the rule pair (4x4, 3 to 4 in a row) no carried part helped at 0.90 (4,960 to 7,680 against 6,880), and locking the body or the first two layers hurt (score after 20,000 games 0.85 and 0.88 against 0.944).

Does the first game survive (`exp-124`; exact score on the first game, before and after the second game; no practice unless stated):

| First, then second game | first game before | first game after |
|---|---|---|
| tic-tac-toe then 4x4 | 0.952 (0.950-0.953) | 0.888 (0.874-0.901) |
| same, with one practice round (32 games) on tic-tac-toe after each 320 second-game games | 0.952 | 0.924 (0.916-0.928) |
| 4x4 3-in-a-row then 4-in-a-row | 0.952 (0.950-0.954) | 0.809 (0.800-0.822) |
| same, with practice | 0.952 | 0.910 (0.878-0.915) |
| 3x4 then 4x4; 4x4 then 4x5 | 0.951; 0.952 | 0.979; 0.981 (no loss, the first game is improved) |

Practice costs 2,016 first-game games and slowed the rule pair (4-in-a-row never reached 0.95, final 0.936 against 0.950).

Third game (`exp-125`): 3x4, then 4x4: tic-tac-toe, 3x4, then 4x4 reaches 0.95 in 320 (320-960), the same as tic-tac-toe then 4x4 (640, 320-960). Four-in-a-row after 3x4 and 4x4: 0.90 in 3,840 (2,240-5,120); after tic-tac-toe, 3x4 and 4x4: 2,560 (2,240-3,200), against 6,240 (3,200-7,040) after 4x4 alone and 6,880 (5,120-10,560) from nothing. So more earlier games helped the four-in-a-row game at 0.90 (ranges apart from nothing) but not at 0.95 (1 of 6 never; others 12,800 to 16,960, as from nothing). The first games' scores fall after four-in-a-row, 0.80.

## Verdicts from the calculator

`exp-120` supported. `exp-121` inconclusive (parts for tic-tac-toe then 4x4 and 3x4 then 4x4 supported: 640 and 320 against 4,736 needed; the rule-pair part could not be judged because neither side reached 0.95 in the median; the part "counting the first game gives no saving" supported). `exp-122` inconclusive (tic-tac-toe control supported; rule control unjudged for the same reason). `exp-123` supported, but its first part compares two numbers where one is infinite and carries little weight; use the table. `exp-124` and `exp-125` supported.

## How sure I am

Moderately sure of three things: the carried second game starts high on size and placement changes (six of six runs, ranges apart); the random-winner control gives no gain; a rule change does not transfer here. Less sure of the sizes of gain at 0.95 (resolution is 320 games, six runs) and of the part-carrying ranking (differences of a few hundred games). Not checked: other network sizes, other learning rates (one setting, taken from the earlier bridge work), search-based players like the Connect Four trainer, 6 by 7 Connect Four. The gain in this net may owe much to a design that reads the board the same way at any size, so it should not be assumed to carry to the larger Connect Four net without a run. One tic-tac-toe then 4x4 run shows one dip to 0.72 near 2,000 games before recovering (seen in the plot).

## One command to show me wrong (about 3 minutes)

Check that a network trained on 4x4 three-in-a-row is not just generally good: score its untouched weights on 4x4 four-in-a-row (I claim 0.81) and the from-nothing network at the same number of games (the from-nothing curves in the plot start near 0.77 to 0.80, so a carried 0.81 is at most a small head start; if the carried score were above 0.90 my rule-change claim would be wrong).

```
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/transfer && OMP_NUM_THREADS=1 taskset -c 5 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python -c "
import torch; from tlib import *
sd,_=pretrain(('d44k3',),0); n=Net(); n.load_state_dict(sd); print('carried, untouched', score_net(n,'d44k4'))
torch.manual_seed(0); m=Net(); L=Learner(game('d44k4'),m,yard('d44k4'),seed=0); play(L,320); print('scratch after 320 games', L.score(count=False))"
```

## Next

1. Run the same pairs with the Connect Four trainer (search-based) on a 6 by 5 four-in-a-row board to see whether the size-independence of the board reading is what makes this work.
2. Try mixed lessons (the first game's solved positions as extra targets) to stop the first game falling after a rule change.
3. Longer first games: the first games here stop at 0.95 exactly; more training may raise the zero-shot score.
