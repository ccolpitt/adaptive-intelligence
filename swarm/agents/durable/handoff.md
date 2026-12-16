# 20261216 Handoff, round twelve: `durable` (logical core 1, seeds 12100 to 12199)

Nothing is running. Code and results (small json files, no weights) are in `growing_networks/work/durable/`. Nine experiments are registered and reported: `dp001` to `dp009`.

## The plain answer

**Yes, showing a network tasks it has already learned makes it forget less, but the cheapest effective way differs by task set, and it always costs exposures.** On the 16-task ladder, the learner that practises only a task a test found wrong lost 88 learned-task slips per run (a slip is a learned task found wrong again, counted by a separate free check every 25 steps); showing every learned task again every 25 steps cut that to 19.5, and every 100 steps to 55.5, at 1.13 to 1.15 times the compute. After teaching a second set of tasks with no practice of the first, the first set kept 0.79 of its questions right under today's rule, 0.90 to 0.96 with rehearsal or 10 extra steps after learning, and 0.75 with no tests at all. Of the hand-set numbers, only the step size (halving it costs 1.41 times the compute) and the stall window (1.13 to 1.21 times; exposures 0.81 to 1.45 times) matter on the ladder.

## Words used

- **Exposure**: one showing of one question, with its right answer, in a step that changes the network. A step on a task shows each of its questions once. I also say "showings of each question" (the number of changing steps on a task).
- **Slip**: a learned task found wrong again. **True slips**: slips seen by a free check of every learned task every 25 steps, which the learner never sees (reporting only); the same for every arm. **Slips found**: those the learner's own tests or rehearsals found.
- **Rehearsal step**: a training step on a task that is already right, forced to change the network (charged like a step on a wrong task, 3 forward passes).
- **Durability** `D`: share of a task's questions still right after later tasks were taught with no practice of it (`wiki/Formal definitions.md` 2a). I report the mean over the first-phase tasks (`D_share`) and the share of those tasks with every question right (`D_tasks`). **Relearning saving** `R`: 1 minus (showings of each question to learn the task again alone from the end state) over (showings to learn it the first time); tasks learned at once are skipped. Compute is multiply-adds counted as in round eleven.

## The arms, exactly (all inside the learner of round eleven; arm a reproduces it to the last multiply-add, seed 12190: 4,173,199,307, 131 slips)

| Arm | Rule |
|---|---|
| a | practise only a task a test found wrong (round eleven) |
| b25, b100 | as a, and every learned task gets one rehearsal step every 25 or 100 steps |
| c25 | as b, but a task's interval starts at 25 steps, doubles each time the rehearsal finds it still right, and returns to 25 after a slip |
| d10, d30 | as a, and right after a task first has every question right it gets 10 or 30 more changing steps before it counts as learned |
| e | no tests, no practice: a task is trained until its own pass is right and then left alone (the control that shows how much is forgotten) |

## Table 1: slips, exposures, compute (medians over 10 starts, seeds 12100 to 12109; `dp001` ladder with 40 neurons; `dp005` 24 bank tasks, order C, 16 starting neurons, 4 added when stuck)

| Arm | Ladder true slips | Ladder compute, billion multiply-adds | Ladder exposures (thousand question showings) | Bank true slips | Bank compute | Bank exposures | Tasks right at the end, ladder / bank |
|---|---|---|---|---|---|---|---|
| a | 88 | 3.06 | 828 | 94 | 1.37 | 296 | 16 / 24 |
| b25 | 19.5 | 3.50 | 966 | 37.5 | 1.54 | 378 | 16 / 24 |
| b100 | 55.5 | 3.46 | 941 | 80 | 1.40 | 302 | 16 / 24 |
| c25 | 36 | 3.30 | 893 | 46.5 | 1.39 | 318 | 16 / 24 |
| d10 | 50 | 3.77 | 1031 | 120.5 | 2.79 | 600 | 16 / 24 |
| d30 | 77.5 | 5.65 | 1563 | 154.5 | 6.48 | 1254 | 16 / 24 |
| e (control) | 14.5 | 2.62 | 717 | 25 | 0.84 | 267 | 4 / 3 |

Lower slips is better. Arm e shows few slips only because it has few learned tasks to slip from: it ends with 4 of 16 (0.81 of questions) and 3 of 24 (0.76) tasks right, so about 12 of 16 and 21 of 24 learned tasks were forgotten with no tests and no practice. Slips per task learned (true slips over 16 or 24): a 5.5 and 3.9; b25 1.2 and 1.6; c25 2.3 and 1.9. Spaced rehearsal (c25) gets 76 percent of b25's slip reduction on the ladder and 84 percent on the bank, for 0.24 and 0.02 billion extra multiply-adds against b25's 0.44 and 0.17. Extra steps straight after learning (d30) do not reduce slips: they cost the most and slips stay at 77.5 and 154.5.

## Table 2: durability and relearning (medians over 10 starts; phase 1 teaches the first tasks with each arm; phase 2 teaches the rest by arm a among themselves, with no test and no practice of phase 1 tasks)

| Split | Arm | `D_share`: share of phase 1 questions right after phase 2 | Share of phase 1 tasks with every question right | Relearning saving `R` | Phase 1 exposures (question showings) |
|---|---|---|---|---|---|
| ladder, 8 then 8 (`dp003`) | a | 0.785 | 0.31 | 0.71 | 3,877 |
| | b25 | 0.902 | 0.62 | 0.86 | 3,644 |
| | b100 | 0.785 (no rehearsal fell due) | 0.31 | 0.71 | 3,877 |
| | c25 | 0.894 | 0.56 | 0.80 | 3,657 |
| | d10 | 0.959 | 0.81 | 0.91 | 3,845 |
| | d30 | 0.973 | 0.88 | 0.92 | 5,983 |
| | e | 0.751 | 0.25 | 0.67 | 3,856 |
| ladder, 12 then 4 (`dp004`) | a | 0.809 | 0.42 | 0.80 | 13,168 |
| | b25 | 0.866 | 0.58 | 0.84 | 13,257 |
| | b100 | 0.854 | 0.58 | 0.83 | 13,216 |
| | c25 | 0.855 | 0.54 | 0.84 | 13,030 |
| | d10 | 0.878 | 0.58 | 0.84 | 18,086 |
| | d30 | 0.891 | 0.58 | 0.85 | 30,180 |
| | e | 0.726 | 0.29 | 0.64 | 11,680 |
| bank, 12 then 12 (`dp006`) | a | 0.740 | 0.17 | 0.86 | 217,510 |
| | b25 | 0.799 | 0.25 | 0.88 | 220,526 |
| | b100 | 0.775 | 0.25 | 0.87 | 215,074 |
| | c25 | 0.751 | 0.25 | 0.87 | 221,136 |
| | d10 | 0.791 | 0.25 | 0.89 | 373,781 |
| | d30 | 0.839 | 0.25 | 0.91 | 663,104 |
| | e | 0.572 | 0.08 | 0.75 | 206,940 |

Which arm gives the most durable learning per exposure spent: gain in `D_share` over arm e per 10,000 extra phase 1 exposures over arm e (higher is better). Ladder 8 then 8: d10 and b25 and c25 cost no extra exposures (their phase 1 is no longer than a's), so they are free gains. Ladder 12 then 4: c25 0.96, b25 0.89, b100 0.83, a 0.56, d10 0.24, d30 0.09. Bank: b100 0.25, b25 0.17, a 0.16, c25 0.13, d10 0.013, d30 0.006. **Answer: occasional rehearsal (b100, c25, b25) gives the most durability per exposure; extra steps after learning give the highest durability in the end but at 10 to 100 times worse exposure efficiency except on the very small tasks.** Note arm a already gains over e (the learner's own tests repair slips). Differences among arms of 0.01 to 0.03 on the bank (a, b100, c25, d10) are inside the spread between starts (not tested for significance; 10 starts).

Relearning saving is high for every arm (0.64 to 0.92) and moves with durability; on the bank all arms but e are 0.86 to 0.91, so rehearsal buys little extra there.

## Table 3: the hand-set numbers (`dp007`; ladder, start 8 neurons, add 4 when stuck, learner a; 5 starts, seeds 12150 to 12154; ratios are the median over starts of each setting over the base setting on the same start)

Base: progress window 4 visits (`lpw`), 10 percent random choices (`eps`), test every 25 steps (`tau0`), stall window 30 steps (`win`), fall counting as progress 5 percent (`drop`), 4 neurons per addition (`grow`), cap 160 neurons (`hmax`), give up after 3 additions (`park_n`) with loss not down 20 percent (`park_drop`), whole test (`frac` 1.0), step size 0.02 (`lr`), 8 starting neurons (`H`), initial hidden weight spread 0.5 (`w_scale`).

| Number, new value | Compute / base | Exposures / base | True slips / base | Tasks right (of 16) |
|---|---|---|---|---|
| lpw 2 / 8 | 1.02 / 1.01 | 0.99 / 1.07 | 0.92 / 1.00 | 16 / 16 |
| eps 0.05 / 0.2 | 1.09 / 1.02 | 1.02 / 1.02 | 1.00 / 1.08 | 16 / 16 |
| tau0 12 / 50 | 0.96 / 1.03 | 0.93 / 1.08 | **0.51** / 0.97 | 16 / 16 |
| win 15 / 60 | **1.21 / 1.13** | **0.81 / 1.45** | 0.81 / 1.38 | 16 / 16 |
| drop 0.025 / 0.1 | 1.04 / 1.02 | 1.08 / 0.88 | 0.92 / 0.74 | 16 / 16 |
| grow 2 / 8 | 1.07 / 0.99 | **1.30 / 0.82** | 1.18 / 0.70 | 16 / 16 |
| hmax 80 / 320 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 16 / 16 |
| park_n 2 / 6 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 16 / 16 |
| park_drop 0.1 / 0.4 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 16 / 16 |
| frac 0.5 (doubling is impossible) | 0.99 | 1.03 | 0.89 | 16 |
| lr 0.01 / 0.04 | **1.41** / 0.99 | 1.21 / 1.02 | 0.97 / 1.00 | 16 / 16 |
| H 4 / 16 | 0.95 / 0.99 | 0.98 / 0.87 | 1.03 / 1.10 | 16 / 16 |
| w_scale 0.25 / 1.0 | 1.08 / 1.06 | 1.01 / 1.05 | 0.87 / 1.08 | 16 / 16 |

**Matter (on the ladder):** step size (only below 0.02), stall window, neurons per addition (exposures and slips), and, for slips only, the test period (testing every 12 steps halves slips for 4 percent less compute). **Do not matter (within about 10 percent, 5 starts, so not resolved finer):** progress window, random share, fall counted as progress, share of questions tested, starting size, initial spread. **Never fire on the ladder (identical to base to the last digit):** neuron cap, give-up count, give-up fall. They only act on a task that cannot be learned (`sp006` of round eleven used a coin-flip task, which is a control and not a true task, and I did not repeat it). Not varied: the 30,000-step cap (never reached), Adam's decay rates, the answer groups' initial spread 0.1, the multiplier 3 in the work count. The prediction in `dp007` (supported) said the test period and eps do not matter for compute; it did not say the test period matters for slips, which I found.

## Table 4: replacing the two numbers that matter most by what the learner measures (`dp008` ladder, `dp009` bank; 10 starts, seeds 12160 to 12169; ratios are medians of per-start ratios)

The two replaced: the stall window (30 steps) and neurons per addition (4). Designed by me: "stuck" is when every open task has had 8 visits since it was opened or since the last addition and none has lost 5 percent of its loss between the older 4 and newer 4 visits; neurons added = the number of open tasks.

| Learner | Ladder compute / base | Ladder exposures / base | Ladder slips / base | Bank compute / base | Bank exposures / base | Bank slips / base | All tasks learned |
|---|---|---|---|---|---|---|---|
| base (window 30, add 4) | 1 | 1 | 1 | 1 | 1 | 1 | 10 of 10, both |
| self-measured stall only | 1.24 | 1.83 | 1.58 | 1.05 | 2.29 | 2.48 | yes |
| neurons added = open tasks, window kept | **0.94** | **0.80** | **0.77** | 1.15 | **0.77** | **0.73** | yes |
| both | 1.28 | 1.79 | 1.50 | 1.04 | 1.82 | 1.87 | yes |

So: a count of open tasks instead of "4" is as good or better (ladder: less of everything; bank: 15 percent more compute because it ends with 163 neurons against 118, but 23 percent fewer exposures and 27 percent fewer slips). The self-measured stall test (my version) waits longer and is worse. `dp008` supported, `dp009` refuted (my limit was 1.1 times compute for the neuron count rule; it was 1.15). I did not find a measured replacement for the window that is as good.

## The rule of no outside hands (the ten questions in section 0 of `wiki/Formal definitions.md`)

Met: 4 (every change while learning is a written rule with compute counted, including rehearsal, tests and the final check), 5 (the same settings for all tasks, chosen before the run), 6 (the learner decides for itself when a task is learned; the program still says when a task begins and ends, allowed for now). 7: numpy code, not PyTorch (round eleven's PyTorch port does not have these rules). Not met: 1, 2, 3 (each task has its own answer group chosen by task number, and the task's own input mask is given; inherited from round eleven), 8, 9 (no wall-clock timing), 10 (not asked, no separate networks used; the comparison is between arms). The monitor that counts true slips is free reporting code and is not used by any rule.

## The rule that tasks must be true

All ladder tasks and bank tasks are generated by the rules the task bank checks (arithmetic, logic, comparisons), so every answer is true. No control with made-up answers was used. Arm e is an untrained-practice control, not a false task. Padding of narrower bank tasks with zero inputs changes no answer.

## What was designed, what was found

Designed (mine): arms b, c, d, e, the exposure counters, the true-slip monitor, the two-phase durability protocol, the self-measured stall and neuron-count rules. Found: the numbers above. `dp002` was refuted because my first protocol (arm e's rule in phase 2) left the second half not learned (the bracket tasks undo each other); `dp003` and `dp004` redo it with phase 2 taught by arm a among the second set only. I saw dp002's results before registering dp003 and dp004, and said so there. Pilot seeds 12190 to 12192 were used for checks and for choosing the bank's start size and step size. `slips1` in the two-phase rows counts slips over both phases, not phase 1 only (`true_slips1` is phase 1 only). dp.py was edited after dp001 to dp007 ran (the self-measured options added; the base path computes the same thing in a rewritten block); I did not re-run those to confirm bit-for-bit equality.

## How sure I am

- **High** that rehearsal cuts true slips and raises durability on both the ladder and the bank (same direction in all three splits and both task sets, 10 starts each, large relative to spread), and that no tests and no practice forgets most tasks (4 of 16 and 3 of 24 right).
- **Medium** on which of b100, c25 and b25 is best per exposure: they are close, and the ordering changes with the task set.
- **Medium-low** that the step size and window are the only numbers that matter: 5 starts per setting, effects under 10 percent are not resolved.
- **Low** on the self-measured stall rule: one design, not tuned. The neuron count rule looks good but the bank's compute rose.
- Durability here is one protocol (one later set, no practice); other later sets could behave differently.

## The command that would show me wrong (about 2 minutes; other starts; writes only `dp_check.json`)

```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 1 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python -W ignore /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/durable/run.py /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/durable/dp_check.json full ladder 40 12180-12184 a,b100,c25,e
```

Then `.venv/bin/python growing_networks/work/durable/analyze.py growing_networks/work/durable/dp_check.json ""`. It would show me wrong if true slips of b100 and c25 are not below arm a's, or arm e does not end with most tasks wrong.

## Files

`dp.py` (learner, arms, two-phase protocol), `run.py`, `run_self.py`, `hyper.py`, `hyper_table.py`, `analyze.py`, `register.py`, `reg2.py`, results `dp001.json` to `dp009.json` and logs, pilots `pilot_*.py`, `t_equiv.py`. Notes: `swarm/agents/durable/notes.md`.

## Next

1. Test durability against a later set that builds on the first (the two-arm test of `stepping`).
2. Rehearse by a rule the learner measures (rehearse a task when its margin is small) instead of an interval.
3. Try an adaptive test period (test often after a slip) since tau0 12 halved slips for free.
