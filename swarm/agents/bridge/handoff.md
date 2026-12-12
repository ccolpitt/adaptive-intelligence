# Handoff: bridge (round three)

Started 10:28 UTC, written 12:40 UTC. Nothing is running. Code, per-run result files and logs: worktree `.worktrees/bridge` (branch `swarm/bridge`), folder `growing_networks/work/bridge/`. Weight files (`*.pt`) are in `results/` and are not committed. Experiments `exp-050` to `exp-054` are registered in `growing_networks/records/experiments.jsonl` (main path), each with a verdict from the calculator.

## Carry-over numbers (the point)

Method for all: self-play value learning of the position after one's own move, one-move negamax bootstrap, exact results on finished games, epsilon-greedy play, Adam. The policy reads the board once and picks the move with the highest value (no search). Network: two 3x3 convolution layers of 8 channels (the "body", the same weights fit any board size) plus a head of 16 hidden units per game (fresh for each game). Board shown from the mover's side (two planes: mine, theirs). Exact yardstick: the share of ALL reachable positions where the move keeps the perfect-play result (tic-tac-toe 4,520 positions; drop-three 23,930). All numbers are 3 seeds (0 to 2); registered before running.

| Step | Training to reach exact score 0.95 (median games, per seed) | With earlier game | From nothing |
|---|---|---|---|
| tic-tac-toe -> drop-three (4x4, 3 in a row, pieces fall; `exp-052`) | games | **5,760** (7,040 / 3,840 / 5,760) | **11,520** (11,520 / 7,680 / 12,800) |
| same, to 0.97 | games | 14,720 | 21,760 |
| same, to 0.90 | games | 1,280 to 1,920 | 2,560 to 4,480 |
| drop-three (via tic-tac-toe) -> Connect Four (`exp-053`, solver ladder, 49,920 games) | ladder score | 0.039 to 0.054 | 0.057 (all arms 0.01 to 0.10: no separation) |

- Tic-tac-toe to drop-three: carry-over holds, about 2 times fewer games, faster on 3 of 3 paired seeds. The 60,000 pretraining games for tic-tac-toe are not counted. Work (connection uses, training rows counted 3x, every test counted) to 0.95: carry 11 to 20 e9, scratch 22 to 37 e9.
- Drop-three to Connect Four: **not measurable at this budget.** After about 50,000 games every arm is at 0.01 to 0.10 on the 168-game solver ladder (the baseline of the other stream reached 0.20 by cycle 8, far more training). Mean over seeds at 40k games: scratch 0.064, from tic-tac-toe body 0.039, from chain body 0.054. The registered prediction (chain better than scratch) was refuted on 1 of 2 parts and is noise. A real test needs a longer run or a finer yardstick (win rate against the depth-1 solver, or a few hundred more games).
- Mastery (every position right) was **not reached** in any run. Best tic-tac-toe 0.9985 (7 wrong of 4,520, 200,000 games). The wrong positions have 3 to 6 stones on the board and are mostly a missed win (best move wins, chosen move draws or loses); no end-game blunders.

## Representation (`exp-050`, 200,000 games, 3 seeds)

Mover-relative planes: 0.98 reached on 3 of 3 seeds at 37,120 to 41,600 games, final 0.997 to 0.998. Absolute colours plus a "who just moved" plane: 0.98 on 1 of 3 seeds (186,240 games), final 0.969 to 0.980. The relative form is about 5 times cheaper to 0.98 in games.

## Which tiny-network rules held in a game

| Rule | Held? | Evidence |
|---|---|---|
| Remove what is idle after mastery | **Yes** | `exp-051`, `exp-054`: removing the least useful head unit one at a time without retraining kept the score within 0.002 in 12 of 12 runs. 16 -> 10 to 11 units, 32 -> 22 to 24, 64 -> 44 to 50, 8 -> 1 to 4. |
| Add a unit when learning stalls | **No** | `exp-051`: start 2, slow stall test: ends at 4 to 6 units, 0.90 to 0.94. `exp-054`: faster test: 12 to 20 units, 0.934 to 0.940, below a fixed 16 (0.980 to 0.990) and a fixed 32 (0.984 to 0.986). Two seeds ended on exactly the same score (0.9400). Cause not isolated (late units under a decayed step size, or a plateau like the tiny-network wall). |
| Too-small start is a dead end | **Yes, as a flat start** | fixed 2 units: 0.587, 0.587, 0.897; fixed 8: 0.587 on one of three seeds. The identical 0.5865 on three runs is a net that outputs one constant. |
| Freeze what the old skill depends on keeps it | **Yes, with a price** | `exp-052`: frozen body keeps tic-tac-toe exactly (0.985/0.966/0.971 unchanged) but drop-three takes 17,920 to 21,760 games to 0.95, slower than from nothing (7,680 to 12,800), and ends at 0.954. Whole-body freezing was too blunt for 8 channels. |
| Plain training forgets little | **No in a game** | tic-tac-toe falls from 0.985/0.966/0.971 to 0.852/0.828/0.862 after drop-three (30,000 games), and to 0.615 to 0.708 after Connect Four. In the chain, drop-three falls from about 0.98 to 0.80 to 0.84 after Connect Four. |
| Go back to the old task only when it slips | **Half** | `exp-052`: score tested every 640 games (test counted); 10 rounds (320 games) of tic-tac-toe when below 0.98. Tic-tac-toe ends 0.963/0.941/0.952 (loss cut by about half), new game still fast (0.95 at 4,480 to 5,760), cost 15,040 extra tic-tac-toe games and 111e9 total work against 86e9 for plain. Because tic-tac-toe never reached 0.98 in two seeds, it went back at every test. |

## What I verified and what I assumed

Verified: the exact solver by solving each game completely (tic-tac-toe 4,520 non-terminal positions, first player value 0; drop-three 23,930, value +1; drop-four 4x4 four in a row 134,289, value 0). Every number above is read from per-run JSON files in `growing_networks/work/bridge/results/`, with verdicts from `protocol.judge`. Connect Four scored with the unchanged `SolverLadderBenchmark` (connect4-benchmark@v1).
Assumed or not checked: (1) the work count assumes backward costs twice a forward and counts weights times questions; the convolution boundary is counted as full. (2) Pruning decides by the activity measure on positions fed as if they were afterstates (a proxy), then checks the exact score. (3) Mastery 1.0 may need a different method (see ideas); I did not tune eps, step size or batch beyond three pilots on one seed (eps 0.7 beat 0.5, 0.4, 0.3, 0.2). (4) Several predictions were set after pilots: exp-052's frozen floor (0.98) was above the tic-tac-toe start for 2 of 3 seeds, which is why that part reads refuted. (5) The plateau and cause of failed growth were not isolated. (6) Seeds 100+s were used for the tic-tac-toe pretraining, seeds 0 to 2 for the rest, so arms of one experiment share seeds.

## What I would do next

1. Connect Four carry-over with a sensitive yardstick and 5 times more games (win rate against depth-1 and depth-2 solver, 400 games), 5 seeds; the existing runs show only that 50,000 games is too short.
2. Protect only the body channels the old game depends on (idea i089).
3. Close the last 0.2%: prioritised replay of positions the exact score marks wrong (i091).
4. Growth of channels and an aligned new unit (i090, i093); check whether the failed growth is the late-arrival confound by giving grown units a full step size.
5. Drop-four (4x4, 4 in a row, 134,289 positions) is solved and ready as another rung (`GAME_DEFS["drop4"]` in `lib.py`); not run.

## Files

`games.py` (games, exact solver, yardstick), `net.py` (network, learner, growth and removal), `lib.py` (training loop, resumable results, growth rule, removal), `c4lib.py` (Connect Four ladder adapter), `exp050.py` to `exp054.py`, `chain1.sh`, `chain2.sh`, `results/exp05N/*.json` (per run curves), `t1.py`, `t2.py` (pilots). Ideas filed: i089 to i093.
