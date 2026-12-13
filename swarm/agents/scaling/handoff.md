# Handoff, round eight: `scaling` (17:53 to about 19:50 UTC, 2026-12-13, logical core 1)

Nothing is running. Code, rows and logs are in `growing_networks/work/scaling/` (no weights saved). Per-seed rows are in `growing_networks/work/scaling/res/`, the curve table is `growing_networks/work/scaling/curve.md`.

## The plain answer

**With weights left open, the cost of keeping old tasks right grows faster than the number of tasks mainly because every added task disturbs all earlier tasks (they share the same two inputs and the same answer nodes), so old tasks slip again and again (about 8 slips in the 4th stage and about 100 in the 16th), each slip has to be repaired by lessons and found by tests, and the repairs make every later stage take about 5 times as many steps as the same task needs alone. Part of this is a fault of the present recipe and part is not: the recipe I found cuts the 16-task bill from 57 times separate networks to 13 times (4.3 times cheaper), but the cost of adding one more task still rises with the number of tasks (whole-run ratio 2.1 at 4 tasks, 6.5 at 8, 13.4 at 16), slower than before and not flat.** The best recipe does not carry over: on the whole task ladder and on four different skills it is worse than the old recipe.

What was designed and what was found: the task family, the one-hot task selector and the tuned sizes are unrelated's (round seven). The recipe pieces are my changes, each registered and measured. One of them (charging each task only for the answer nodes it uses) is a counting rule; unrelated's separate networks were already counted that way, so I applied it to the shared network too, and I say below how much of the saving it is.

## What every number counts

"Ratio" is the compute of one network taught the tasks in turn, divided by the summed compute of one separately tuned network per task, for the same seed, in multiply-adds with unrelated's ledger (a training step on q questions costs 3 times the connections times q, a test costs connections times q; failed attempts count). Task family: different operations (less, greater, le, ge, neq, equal, max, min, absdiff, addmod, submod, mulmod, add, rsub, sub, mul) on the same two numbers (8 values each), easy to hard. "Slip" is a test finding an old task that was fully right at the previous test now not fully right. The shared network size and step size at each number of tasks are the ones unrelated tuned for the baseline (24 neurons at 4 tasks, 48 at 8 and 16); I did not retune them per recipe. All figures are medians over 10 seeds not used for tuning (different seeds per experiment, listed below). My learner `sc.py` reproduces unrelated's compute exactly (366,568,832 / 1,340,767,424 / 7,025,840,000 at 4, 8, 16 tasks, seed 200).

## 1. The bill taken apart (`sc001-bill-taken-apart`, supported; seeds 600 to 609)

| Tasks | Shared total | New task | Lessons on old tasks | Tests | Separate total | Ratio | Slips | Steps shared / alone (same size) / separate |
|---|---|---|---|---|---|---|---|---|
| 2 | 7.7e7 | 5.4e7 | 2.0e7 | 3.1e6 | 3.2e7 | 2.4 | 2 | 110 / 115 / 175 |
| 4 | 2.1e8 | 9.6e7 | 1.1e8 | 9.9e6 | 4.6e7 | 4.6 | 30 | 415 / 440 / 350 |
| 8 | 1.3e9 | 4.9e8 | 7.5e8 | 9.5e7 | 9.0e7 | 15.1 | 79 | 730 / 855 / 638 |
| 16 | 7.6e9 | 2.3e9 | 4.3e9 | 9.7e8 | 1.3e8 | 57.2 | 552 | 3095 / 1380 / 1000 |

From 4 to 16 tasks the separate bill grows 2.8 times, the new-task term 24 times, lessons 40 times and tests 98 times. Lessons are the largest term (56 percent at 16 tasks); tests grow fastest but are 13 percent of the bill. The 57 splits into three factors: the shared network costs 3,875 connections per question against 615 on average for a separate one (6.3 times: size tuned for the last task, a wider input with the selector, and an answer layer of 35 nodes where each task uses 3 to 15); it takes 3,095 steps against 1,000 (3.1 times); and each step also carries lessons and tests (about 2.9 times). Stage by stage, the 16th task needs a median of 510 steps in the shared network against 90 alone on a fresh network of the same size (5.9 times; 4.1 to 7.1 over seeds), while slips per stage rise from 1 (stage 2) to 8 (stage 4) to 102 (stage 16). The new task itself is not harder; the repair work grows.

## 2. Cheaper tests and lessons (`sc002-cheaper-tests-and-lessons`, **refuted**; seeds 610 to 619; ratio to baseline compute at 16 tasks, then all-right out of 10)

Tests every 25 steps instead of 10: 2.46 times the baseline, 8 of 10 right. Every 50: 2.57, 0 of 10. A random quarter of an old task's questions per test: 1.17, 10 of 10. Only the four old tasks not tested for longest: 1.10. Lessons only on the questions an old task got wrong: 2.85, 0 of 10 right (4 tasks: 3.1 times, 8 tasks 3.6 times). Lessons on one old task instead of two: 2.48, 5 of 10. Lessons on a random quarter of an old task's questions: 1.32. No lessons in the first ten steps: 1.11. **Only more lessons helped:** up to four old tasks 0.85, 10 of 10 right. Reading: fewer or later repairs cost more, because slips pile up and each stage then needs far more steps; tests are too small a term (13 percent) for saving on them to matter. Prediction part "wrong-questions-only lessons save a fifth" failed.

## 3. Less damage in the first place (`sc003-less-damage`, **refuted**; seeds 620 to 629; 16 tasks)

Baseline: 536 slips, 3,005 steps, 53.9 times separate. Twice the neurons: 364 slips and 1,910 steps, but 1.47 times the baseline compute (a bigger network costs more per step than the steps it saves); three times: 2.68. ReLU instead of tanh: 544 slips, 1.37 times; at 4 tasks 6 of 10 runs right. Step size on a weight divided by one plus k times its importance (importance: squared gradient of earlier tasks' loss): k=10 gives 417 slips and 0.92 times the baseline (compute within noise, 10 of 10 right); k=100 1.47 times; k=1000 4.2 times. A penalty on moving weights times importance (strengths 1, 10, 100): no run learned all tasks (0 of 10 at 4, 8 and 16 tasks) because it blocks the new task; the lower totals of those arms are runs that stopped, not savings. So at this scale **making old tasks slip less does not pay**: the ways that cut slips cost more than they save, and the one that costs less (k=10) saves 20 percent of slips and nothing in compute. Not scored: lessons-on-wrong-questions arms at 16 tasks and k=1000 beyond a few seeds (stopped; failing or too slow).

## 4. Wider, constant-size lessons (`sc004-wider-replay`, refuted by a narrow margin on one part; seeds 630 to 639; 16 tasks)

Each step trains the new task plus a fresh random sample of old questions drawn from all old tasks together. Ratio to separate and (paired median) fraction of baseline: pool of 64 questions 40.5 (0.74); 128: 36.5 (0.63); 256: 36.6 (0.60); lessons on all old tasks every step 49.1 (0.80); pool 128 with tests on four old tasks at a time on a quarter of their questions 33.3 (0.59). Baseline 56.6. All 10 of 10 right. The last stage used a median of 220 steps with a pool of 128 against about 460 in the baseline. The registered part "pool 128 below 0.6 of baseline" was judged on ratio of medians (supported by 0.6 percent) while the paired median is 0.63; "eight old tasks cheaper than baseline" was refuted by 1 percent (0.97 paired). The verdict `refuted` stands as computed (second part).

## 5. The curve (`sc005-best-recipe-curve`, supported; seeds 640 to 649)

Best recipe: each task reads and is scored on only its own answer nodes, each step trains the new task plus a pool of 256 random old questions, tests cover 4 old tasks at a time on a quarter of their questions (a full test confirms before a stage ends). Ratio to separate, baseline against best: 4 tasks 4.8 against 3.0; 8 tasks 14.2 against 8.1; 16 tasks 56.2 against 19.1 (0.33 of baseline); 10 of 10 right throughout. The own-answer-nodes counting alone gives 37.0 at 16 tasks (0.66); pooling alone with the full answer layer gives 34.2 (0.60); the two multiply. Slips fall from 522 to 48. Pool 128 is cheapest at 8 and 16 tasks (17.8 at 16) but slips 114 times; pool 512 slips 12 times and costs 23.2.

Cost of adding task number k, beside what that task costs alone (`curve.md`, the 16-task run): the baseline's stage cost is 32 to 82 times the separate cost of the same task, with no trend after the first few stages (so inside one fixed-size run the baseline is a roughly constant multiple of 50 to 70, not a growing one); the best recipe's is 11 to 28 times (median about 20). The whole-run ratio still rises with the number of tasks because the shared network is sized for the last task and charged from the first stage on: after only the first 4 tasks of the 16-task run the best recipe already stands at 17.5 times separate, against 3.0 for a run built for 4 tasks.

## 6. Growing the network (`sc007-grow-the-network`, supported; seeds 660 to 669)

Starting at 8 hidden neurons and adding neurons at the start of each stage (new neurons added to both layers with zero outgoing weights, so the function is unchanged) up to the tuned size at the last stage: ratio to separate at 4 / 8 / 16 tasks: baseline 4.2 / 15.3 / 57.6; best recipe at fixed size 2.9 / 8.5 / 18.7; best recipe grown 2.1 / 6.5 / **13.4** (range at 16 tasks 10.9 to 15.3), 10 of 10 right. In the grown 16-task run the cost of a stage as a multiple of the separate cost of that task is 9.8 for stages 1 to 8 and 14.1 for stages 9 to 16 (late over early 1.35 as the median of per-seed quotients). Growth without the pool (baseline lessons) gives 27.9 at 16 tasks: both pieces are needed.

## What the curve is, in plain words

For the best recipe the cost of adding the nth task is a multiple of that task's separate cost that rises slowly with n: about 2 for the first four tasks, about 10 over stages 1 to 8, and about 14 over stages 9 to 16 (grown network). Each doubling of the number of tasks multiplied the whole-run ratio by 3.1 and then by 2.1 (2.1 to 6.5 to 13.4), against 3.6 and 3.8 for the baseline. I call it **rising slowly, no longer rising fast, not flat.** I did not run 32 tasks (the family has 16 operations; I did not build more, and the sizes would need tuning), so whether the multiple levels off near 15 or keeps rising I cannot say. The honest reading for the project owner: weights left open can be made roughly 4 times cheaper than the round-seven recipe on this family, and the growth looks like a fault of the recipe in part (tests and slow repairs) and in part of capacity (a network sized for many tasks costs more per question however it is trained), but at 16 tasks it is still 13 times separate networks.

## 7. Does it carry over? (`sc006-does-it-carry-over`, **refuted**; seeds 650 to 659)

No. Four different skills (d_skills, 4 tasks): unrelated's recipe 6.16 times separate (4.06 to 14.47); own answer nodes alone 6.96; own nodes with pool and rotating tests 9.97 (3.53 to 19.26); all right 10 of 10. Whole 16-task ladder (ladder16's headline network of 64 neurons, one layer; ratio to the 16 tuned separate networks): baseline 0.73 (0.46 to 0.99; below the 0.85 figure; all right 10 of 10), lessons on all old tasks every step 0.99, pool of 256 old questions 1.21, pool with rotating tests 1.20. On the ladder, tasks are nested and rarely slip, so the baseline's lessons-only-when-slipped is already cheap, and a pool that trains old tasks at every step pays for lessons that are not needed. The recipe helps where old tasks conflict (different operations on the same numbers) and hurts where they do not. A recipe that chooses by the slip rate (pool only when slips are seen) is the obvious next step.

## How sure I am

Sure of direction and size on this family: every arm in the headline comparisons had 10 of 10 seeds right and the ordering baseline > pooled > grown held in 10 of 10 paired seeds in `sc005` and `sc007`; on five seeds I did not use (900 to 904) the 16-task ratios were 56.0 baseline, 18.6 pooled, 14.0 grown (medians). Less sure of the exact multiples: sizes and step sizes were tuned for the baseline and not retuned for any arm, so every arm is under-tuned and the gaps are, if anything, understated; the pool size and test settings were chosen on seeds 610 to 649 and the headline reruns used fresh seeds, but with the same family. Not tested: more than 16 tasks, other families for the growth rule, retuning the growth schedule. The answer-node counting rule is a ledger choice (a sparse readout per task); under unrelated's original ledger of a full answer layer the pooled recipe gives 34.2 (0.60), and growth was not run with the full layer.

**Command that would most quickly show me wrong (about 10 seconds a seed, any seeds, writes no result file; it appends separate-network bills for new seeds to `growing_networks/work/scaling/sepcache.json`):**
`cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/scaling && OMP_NUM_THREADS=1 taskset -c 1 ../../../.venv/bin/python verify.py 910 911 912 913 914 915 916 917 918 919`
It prints, for 16 different operations on one network, the ratio to separate networks for the baseline (I claim about 55), the pooled recipe (about 19, below half the baseline) and the grown network (about 14, below the pooled one), and whether every task was right. A grown ratio above the pooled one, or above 25 for the baseline-over-pooled gap closing, shows me wrong.

## Mistakes and caveats for the next agent

1. `from ul import *` overwrote my `HERE`, so the first baseline rows and the separate-bill cache were written into `growing_networks/work/unrelated/`; I moved them to `growing_networks/work/scaling/` straight away (they were my files; nothing of unrelated's changed) and renamed the variable to `MYDIR`. `sc001` rows are unaffected.
2. `sc.py` was edited once after `sc001` was registered (the path fix only). `sc3.py` was extended with the growth option after `sc005` ran; the version `sc005` used is `sc3_nogrow_backup.py` (plus identical logic). `sc2.py` fixed a crash (pool with no old tasks at stage 1) after its first pool runs failed; those reruns used the same seeds.
3. The `sc003` result note says "(one run in ten learns faster)" for k=10; I did not check that and it should be ignored. The numbers in that note are right.
4. `teach3` (own answer nodes) is a separate implementation from `teach2`; with full answer nodes it differs a little from `teach2` per run (250.6e6 against 270.0e6 for seed 630 at 4 tasks), so compare arms only within the same learner (the `nh_` arm is the control).
5. Penalty arms have no meaningful compute: they stop at the step cap, so their totals are not savings.

## Next

1. Run 32 tasks (add the 16 linear forms a·k1 + b·k2 mod 8 to the operations) with the growth rule, size tuned for growth, to see whether the late multiple stays near 14.
2. Make the choice of replay depend on the slip rate so the ladder keeps its 0.73 and conflicting families get the pool; test on the four skills.
3. Retune size, step size and pool for each arm (every arm here used the baseline's).
4. Compare with freezing the incoming weights of neurons old tasks use (round seven's `r001` to `r005`) on this same family, at 16 tasks, to give the owner the two ways side by side.

## Files

`sc.py` (instrumented learner `teach2`, separate-bill cache), `sc2.py` (adds the pool), `sc3.py` (own answer nodes, growth), `sc3_nogrow_backup.py`, `arms.py`, `arms2.py`, `arms3.py`, `run_arm.py`, `run_arm2.py`, `run_arm3.py`, `bill1.py`, `rep.py`, `rep2.py`, `rep6.py`, `rep7.py`, `curve.py`, `ladder_carry.py`, `verify.py`, `register1.py` to `register7.py`, `chain_a.sh` to `chain_h.sh` and logs, `res/*.jsonl` (one row per run), `sepcache.json`, `curve.md`.
