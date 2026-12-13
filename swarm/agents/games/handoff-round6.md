# Handoff, round six: `games` (restarted agent)

## Answer to the question
At 3,000 self-play games from random weights, none of the design choices tried changed how fast Connect Four is learned by more than the difference between two runs of the same design. Four baseline runs (seeds 1 to 4) scored between 0.077 and 0.219 on the solver ladder (the 168-game yardstick, no search; "level" below is the mean of the scores at 2,600, 2,800 and 3,000 games), a spread of 0.142. Every arm lies inside that spread, so every arm is LEVEL.

## What came from before and after the restart (restart at 03:27 UTC, 13 Dec)
- Before the restart, finished at 3,000 games: base_s1, base_s2 (baseline seeds 1, 2), s42_s1 and s4_s1 (random draws for 42 and for 4 moves), conv2_s1, conv5_s1, c16_s1.
- Cut off and resumed from their last saved cycle after the restart (14:25 UTC): c32_s1 (from 2,800 games), lr3e-3_s1 (from 2,200), lr3e-4_s1 (from 1,800), base_s3 (from 1,400, an extra baseline). Added after the restart: base_s4 (a fourth baseline, from scratch).
- The check of the earlier agent's numbers: I did not re-run one of its headlines. The four resumed runs continued from saved state; the extra baselines (seeds 3, 4) are new draws of the same design and gave levels of 0.132 and 0.077, in the range of seeds 1 and 2 (0.219, 0.097). The earlier numbers for base_s1/2 were read from their curves files, not re-computed.

## Table (ladder score at given games played; each is one 168-game ladder pass)
Full tables for all 12 measures are in `swarm/agents/games/out/round6_table.txt`; picture `swarm/agents/games/out/round6_curves.png`.

| run | 800 | 1600 | 2400 | 3000 | level | weights |
|---|---|---|---|---|---|---|
| base s1 | 0.062 | 0.119 | 0.173 | 0.214 | 0.219 | 81,885 |
| base s2 | 0.018 | 0.074 | 0.071 | 0.098 | 0.097 | 81,885 |
| base s3 | 0.042 | 0.089 | 0.101 | 0.164 | 0.132 | 81,885 |
| base s4 | 0.018 | 0.036 | 0.039 | 0.095 | 0.077 | 81,885 |
| 42 random moves | 0.027 | 0.051 | 0.113 | 0.125 | 0.109 | 81,885 |
| 4 random moves | 0.071 | 0.176 | 0.155 | 0.226 | 0.250 | 81,885 |
| 2 conv layers | 0.006 | 0.080 | 0.086 | 0.173 | 0.166 | 44,829 |
| 5 conv layers | 0.086 | 0.116 | 0.170 | 0.181 | 0.153 | 155,997 |
| 32 detectors | 0.059 | 0.122 | 0.134 | 0.208 | 0.176 | 25,629 |
| 16 detectors | 0.012 | 0.027 | 0.071 | 0.098 | 0.094 | 11,325 |
| lr 0.0003 | 0.045 | 0.080 | 0.140 | 0.095 | 0.092 | 81,885 |
| lr 0.003 | 0.012 | 0.062 | 0.086 | 0.128 | 0.133 | 81,885 |

Baseline mean level 0.131. Differences from it: 42 moves -0.022, 4 moves +0.119, 2 layers +0.034, 5 layers +0.021, 32 detectors +0.044, 16 detectors -0.037, lr 0.0003 -0.039, lr 0.003 +0.001. Spread 0.142 (the largest minus the smallest of four baseline levels). All LEVEL. Arms are single runs (seed 1).

## Verdicts, one per arm (my reading; the registry does not compute them)
- exp-066 baseline spread: PREDICTION REFUTED (predicted levels within 0.08 across two seeds; two seeds differ by 0.122, four by 0.142). Only seed 1 reached ladder 0.20 (at 2,567 games), so "both reach 0.20" also fails.
- exp-067 random draws: 42 moves is LEVEL (-0.022), which matches the prediction "not ahead". 4 moves is LEVEL (+0.119, the highest single level, but inside the spread). The prediction about distinct positions failed: 42 moves saw 32,064 distinct positions at 3,000 games against 44,353 to 48,366 for the baselines (about 30% fewer, not 5% more), and 4 moves saw 47,883, not fewer. Partly supported on the level, refuted on positions. Why 42 gives fewer is not tested; I suspect random late moves end games sooner or repeat the same lines, but I did not check. Notes: 42 moves ends with the best win rate against random (0.995) and the worst against the 2-ahead solver (0.049); 4 moves has the best 2-ahead (0.242) and lowest losses; both are single runs.
- exp-068 depth and width: 16 detectors is LEVEL (-0.037), so the prediction that it is BEHIND is refuted at this resolution; 32 detectors, 2 layers, 5 layers are LEVEL as predicted. 16 detectors used 1,745 processor seconds against 2,693 (baseline seed 1) for the same games, with 11,325 weights.
- exp-069 learning rate: 0.0003 is LEVEL (-0.039), prediction that it is BEHIND refuted at this resolution. 0.003 is LEVEL in level, as predicted. It had the only dead-unit rise (1.0% of ReLU units never firing at 3,000 games against 0.2% for the baselines).

## Units
Dead = share of ReLU outputs (every channel at every board cell, plus the 128-node layer) that never exceeded 0 on a fixed sample of 1,500 positions. Blown up = share whose largest output on that sample exceeded 10: effectively zero in every run (at most 0.05%). No convolution detector was dead everywhere in any run, unlike the champion's 17 of 64.

## What it suggests for the small networks
At this length, with scores good to about 0.05 per pass and 0.14 between seeds, Connect Four cannot rank these designs, so the growing-network agents should not read a design difference from a single run. The one actionable result is cost: 16 detectors (11,325 weights) reached the same band as 81,885 weights with 35% less processor time, which supports growing small and measuring against a multi-seed spread. Random draws for the whole game cost about 30% of the distinct positions and did not help.

## How sure
Sure the spread between same-design runs is large (four runs). Not sure any arm truly equals the baseline; with one seed each and spread 0.14 only an effect over about 0.14 could have been seen. A 6,000-game or multi-seed run could separate "4 random moves" (+0.12) from the baselines.

## Quickest check that could show me wrong (under ten minutes)
`cd .worktrees/games && taskset -c 5 .venv/bin/python experiments/c4_curves.py --name chk --seed 5 --games 400 --out $KIROCREW_SCRATCH/chk` (about 7 minutes). Baseline seeds 1 to 4 at 400 games scored ladder 0.012 to 0.030 and win rate against the 1-ahead solver 0.06 to 0.13. A seed-5 result far outside those ranges would show that even the early curve is not stable across seeds. (Early spread is small; the large spread appears only after about 2,000 games, so this check tests the setup, not the 3,000-game claim.)

## Tests and code
Full `python -m pytest -q` in the working copy: 338 tests, all dots (none failed); the run printed no final count line, so 338 is my count of the dots (4 rows of 72 plus 50).
Code in `.worktrees/games`: experiments/c4_curves.py, experiments/compare_runs.py, experiments/exp_066_design_sweep.py (registers exp-066 to 069). Resume command: `swarm/agents/games/queue6b.sh`. No weight files in git (run folders are under the ignored runs/).
