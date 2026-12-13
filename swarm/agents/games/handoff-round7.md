# Handoff, round seven: `games`

## Answer
With four runs per design, drawing the move at random for only the first 4 moves ended higher on the solver ladder at 3,000 games than drawing for 12 or for 42 moves, but not clearly: the 4-move median level is 0.180 against 0.115 (12 moves) and 0.111 (42 moves), and the 4-move runs are not separated from the 12-move runs by more than chance (exact rank test p = 0.10 on the ladder). At 6,000 games the advantage is gone. No yardstick I tried is clearly quieter and also trustworthy.

## What the numbers count
"Level" = mean of the ladder score (168 solver-ladder games, no search; 0 to 1) at 2,600, 2,800 and 3,000 self-play games. Each design has four runs (seeds 1 to 4), 81,885 weights, search of 50 positions, 3,000 games from random weights.

| design | four levels | median | range |
|---|---|---|---|
| draw for 4 moves | 0.250, 0.148, 0.162, 0.198 | 0.180 | 0.148 to 0.250 |
| draw for 12 moves | 0.219, 0.097, 0.132, 0.077 | 0.115 | 0.077 to 0.219 |
| draw for 42 moves | 0.109, 0.128, 0.109, 0.113 | 0.111 | 0.109 to 0.128 |

Win rate against the 2-ahead solver (draw = half, mean of the last 3 cycles at 3,000 games): draw 4 median 0.179 (0.132 to 0.225), draw 12 median 0.083 (0.060 to 0.135), draw 42 median 0.060 (0.047 to 0.101); exact one-sided p that 4 beats 12 is 0.029 (one of seven measures looked at, so treat as suggestive). Win rate against random: 42 is best (0.992 against 0.973) and 4 is not. Distinct positions seen: 42 moves 34,563, 12 moves 46,229, 4 moves 49,612 (medians). Full tables: `out/round7_designs.txt`, `out/round7_yardstick.txt`, `out/round7_extend.txt`; picture `out/round7_curves.png`.

Outside the spread? Draw for 4 is the only candidate: its minimum (0.148) beats three of the four 12-move runs and all 42-move runs, but 12-move seed 1 (0.219) beats two of the four 4-move runs. By the level alone, none is outside the spread of the others. 42 moves is level with 12 on the ladder (median 0.111 against 0.115) but its four runs agree closely (range 0.019).

## Step 1: yardstick (exp-080)
Gap between best and worst baseline run at 3,000 games divided by the mean gain: ladder 1.85 (gain 1,000 to 3,000 games, 0.077); win rate vs 1-ahead 1.28; vs 2-ahead 1.40; vs random 0.82; policy loss 2.3; value loss unusable (no gain). New measures on 500 exactly solved positions (random play stopped at 16 to 30 moves; the network's top move with no search keeps the game's outcome): only final checkpoints were saved, so their gain is measured from the untrained network, not from 1,000 games. On that basis: ladder 1.08, move-keeps-outcome 0.58, win rate vs 1-ahead 0.60. Smallest ratios (vs random 0.09, value sign 0.11) belong to measures near their ceiling that barely separate designs. Answer: by the brief's ratio, win rate against random looks quietest, but it saturates and is useless for ranking; among useful measures the win rates against the solvers (1.3 to 1.4) beat the ladder (1.85), a small gain. The solved-position measure ranks the designs opposite to the ladder (42-move draw highest, 0.805 median kept, 4-move lowest, 0.706), probably because its positions come from random play, which resembles the 42-move training. Verdict inconclusive. Caveat: the 4-move seed 2 checkpoint at 3,000 games was overwritten when the extension began, so the solved-position measures have three 4-move runs, and the extra "hard positions" measure exists only for the new runs.

## Step 4: 6,000 games (exp-082)
Baseline seeds 1 to 4 at 6,000 games: 0.387, 0.383, 0.274, 0.365 (range 0.113, against 0.142 at 3,000). Draw for 4 moves, seeds 1 and 2: 0.412, 0.301. Baseline range at 1,000, 2,000, 3,000, 4,000, 5,000 games: 0.054, 0.086, 0.142, 0.119, 0.143, so the spread opens until about 3,000 games and then stays. The 4-move edge does not persist (one run top, one below the baseline median). Prediction refuted. Note exp-081's recorded verdict text says "12 of the 16 pairs"; the correct count is 13 of 16 (immutable once recorded).

## For the growing-networks agents
One run per design at this length cannot rank anything: same-design runs range 0.077 to 0.219 on the ladder, and a design that looked like +0.12 on one run is +0.065 on four and nearly zero on two at 6,000. Use at least four runs per design and report the median and range; expect to detect a gap only above about half the within-design range (here about 0.07) with p about 0.1. Pick yardsticks that still move (win rates against depth-limited solvers, ladder) over ones near their ceiling, and average the last three cycles. Design effects differ by yardstick, so choose it before the run.

## How sure
Fairly sure single runs mislead and that 42-move draws are not better. Not sure the 4-move draw helps: p about 0.1 on the ladder, absent at 6,000 on two runs. 

## Quickest check
`cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games && taskset -c 5 ../../.venv/bin/python ../../swarm/agents/games/analyze7.py designs | head -3` (seconds; reprints the levels). To test the claim itself, a fifth 4-move run would take 45 minutes.

## Tests, code
`python -m pytest -q` in the working copy: 338 passed (338 dots, no failures; the quiet output prints no count line). Code: experiments/exp_080_draw_length_four_runs.py, exp_082_extend_6000.py, record_round7_games_verdicts.py; analysis in swarm/agents/games/analyze7.py, solve_positions.py, queue7.sh, queue7b.sh. Run folders in swarm/agents/games/runs/r6 and r7 (git-ignored). Nothing is running.
