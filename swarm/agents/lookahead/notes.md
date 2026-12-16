# 20261216 Notes, agent `lookahead`, round thirteen (kept short; handoff.md is the report)

## Step 1 result (obtained 02:33 UTC): the champion's own depth, one look, no thinking, against the harness's perfect-play program
Share of points = (wins + half the draws) / games over 268 games (14 standard + 120 fresh openings, both seats); 0.5 is level, higher is better for the champion. Depth is in plies (single moves), as in exp-140. Depths 6 and 8 are the games of round twelve (deterministic, re-read).

| Program looks ahead (plies) | Wins-draws-losses, all 268 games | Share of points, all 268 | Standard 14 openings (28 games) | Fresh 120 openings (240 games) |
|---|---|---|---|---|
| 2 | 150-41-77 | 0.636 | 0.768 | 0.621 |
| 4 | 146-39-83 | 0.618 | 0.732 | 0.604 |
| 6 | 124-33-111 | 0.524 | 0.482 | 0.529 |
| 8 | 109-22-137 | 0.448 | 0.571 | 0.433 |
| 10 | 100-29-139 | 0.427 | 0.482 | 0.421 |

The share falls to one half between 6 and 8 plies: by straight-line interpolation at 6.6 plies on all games and 6.6 on the fresh openings. Noise: about 0.03 in a share (268 games), a little more because seats of one opening are not independent.
Verdict exp-150: refuted by my own rule (two clauses failed: depth 2 predicted above 0.85, found 0.636; depth 10 predicted below 0.40, found 0.427; the depth-4 clause and the half-depth clause held). Reading: the champion is a mediocre player against shallow programs too (0.64 against a program that looks 2 plies ahead): it does not "see" far, it plays like a program of about 6 to 7 plies and only loses 0.09 of share from 8 to 10 plies.

## Tools built (all in .worktrees/games/growing_networks/work/lookahead/)
c4solve.c (exact solver and a depth-limited search program in C, about 50 times faster than the harness's Python one; 0 mismatches on 270 moves compared with the harness solver), c4lib.py, lklib.py, kmoves.py, gen_positions.py, build_data.py, run151.py, run152.py, run153.py, play_real.py.
