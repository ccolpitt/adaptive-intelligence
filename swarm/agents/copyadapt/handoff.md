# Handoff, round nine: `copyadapt` (19:50 to about 21:10 UTC, 2026-12-13, logical core 1)

Nothing is running. Code, rows and logs are in `growing_networks/work/copyadapt/` (no weight files; the rows are small json files in `cache/`). The tables below are also in `growing_networks/work/copyadapt/tables.md`, produced by `final_tables.py` from the registered rows.

## The plain answer

**Partly. A changeable copy of all old neurons lets the one task that can benefit from old tasks, B3, be learned in a median of 160 training steps (open weights 80, frozen reading 235, a separate network 475) with every old task left exactly as it was and no lessons, but it does not match open weights, and it costs 10.0 times the compute and 7.4 times the memory of separate networks (open weights: 2.0 and 1.3).** The speed-up is real reuse: with B1 and B2 learned on shuffled answers, B3 takes 485 steps, the same as a separate network. Copying less brings the bill down (copy only the neurons the most related old task relies on and read nothing else: 2.2 times separate compute and 1.6 times separate memory on B1..B4, 1.5 and 1.4 when the fresh neurons use the step size separate networks use), but the saving in steps disappears at the same time (B3 about 410 to 470 steps against 475), so no copy arm I built costs less than separate networks of the same kind of neuron on any family, and none beats open weights on the nested tasks.

What was designed and what was found. The design is mine: copies of old neurons that start equal to the originals, originals frozen, a new answer block that starts as the answer block of the most related old task (a "warm head", which turned out to matter more than the copies, see below), and fresh neurons grown when the loss stalls. The numbers are measured. The ledger, the task families and the separate-network baseline are decide's (round eight), which I copied (`cdl.py`, `cdh.py`) and extended with a column mask.

## What every number counts

- **Steps**: training steps taken in the stage that teaches that task (one step = one pass over all of the task's questions; the 10-step warm-up on 32 questions that every learner here gets is counted as work, not as steps).
- **Compute**: multiply-adds, decide's ledger. A training step on q questions costs 3 times the connections times q; a test costs the connections times q; failed attempts, the warm-up, growth, the single forward pass over the old neurons a task reads, and every choosing step (the probe that finds the most related old task, and the test that switches neurons off) are charged. Connections that are masked off (an earlier copy replaced them) are not counted.
- **Memory**: stored numbers (connections, including biases) of all blocks, including the frozen originals that old tasks still need and every copy.
- **"x separate"** is the arm's compute divided by the compute of `fresh_w` on the same seed: one fresh protected block per task with the same warm-up and growth, i.e. separate networks given every trick. "x S1" is against separate networks tuned per task (round eight's yardstick; `fresh_w` is cheaper, 0.63 of S1 on B1..B4). "Memory x separate" is the same against `fresh_w`'s stored numbers.
- **Combined** = 0.6 times the compute ratio + 0.4 times the memory ratio, both against separate networks, so separate networks score 1.00.
- Seeds 300 to 309 (ten) on B1..B4 and the ladder, 300 to 304 (five) on unrelated tasks. Tuning seeds were 100 to 102. Unused seeds 900 to 904 were used for the verification command below. All medians are over seeds; "right" counts seeds on which every task was fully right at the end.

## 1. B1..B4, four arms and the copy variants (`cp001`, `cp004`, `cp006`, `cp007`; seeds 300 to 309)

| Arm | all right | B2 steps | B3 steps | B4 steps | compute (multiply-adds) | x separate | x S1 | memory x separate | combined |
|---|---|---|---|---|---|---|---|---|---|
| separate (`fresh_w`, every trick) | 10/10 | 325 | 475 | 400 | 8.52e8 | 1.00 | 0.63 | 1.00 | 1.00 |
| separate tuned (S1) | 10/10 | - | - | - | 1.38e9 | 1.60 | 1.00 | 1.95 | 1.74 |
| open weights with lessons | 10/10 | 90 | 80 | 105 | 1.88e9 | 1.99 | 1.23 | 1.29 | 1.71 |
| frozen old neurons read, plus fresh, warm head | 10/10 | 348 | 235 | 372 | 2.26e9 | 2.58 | 1.59 | 2.43 | 2.52 |
| **copy all old neurons** | 10/10 | 460 | **160** | 448 | 8.99e9 | 10.03 | 6.26 | 7.35 | 8.96 |
| copy all hidden neurons (same as the last network here) | 10/10 | 435 | 185 | 398 | 5.82e9 | 6.98 | 4.18 | 5.22 | 6.28 |
| copy all, then give back copies that moved under 0.5 | 10/10 | 460 | 160 | 435 | 7.92e9 | 9.27 | 5.74 | 4.10 | 7.20 |
| copy the neurons the most related old task relies on, read that task's network | 10/10 | 460 | 210 | 422 | 2.95e9 | 3.51 | 2.05 | 2.99 | 3.30 |
| same, fresh neurons read only the task's own inputs | 10/10 | 435 | 322 | 498 | 2.54e9 | 3.04 | 1.73 | 1.95 | 2.60 |
| copy the old answer blocks only ("last layer") | 10/10 | 460 | 235 | 435 | 4.98e9 | 5.14 | 3.57 | 4.31 | 4.80 |
| copy the relied-on neurons and read only them | 10/10 | 448 | 410 | 460 | 1.82e9 | 2.16 | 1.24 | 1.62 | 1.94 |
| same, fresh neurons and head at step size 0.1 | 10/10 | - | 472 | - | - | 1.46 | - | 1.36 | 1.42 |

Per-seed ranges for B3 steps: separate 300 to 550, open 60 to 90, frozen 160 to 385, copy all 135 to 260, copy related 160 to 310, copy relied-on only 360 to 460. Total compute against separate, min to max over seeds: open 1.80 to 2.82, copy all 5.6 to 14.9, copy related 2.85 to 3.96, copy relied-on only 1.50 to 2.39.

Verdicts. `cp001-brackets-four-arms`: **refuted** (five of six parts held: all tasks right on 10/10 seeds, compute above separate (10.0) and above open (5.0 times open's), memory above 3 times separate (7.4), copy faster than frozen (160 against 235); the part that failed is "B3 within 1.5 times open's steps" (160 against a limit of 120)). `cp004-copy-less`: **supported** (relied-on copy: compute 3.5 against 10.0 for copy all, memory 3.0 against 7.4, B3 210 against 160, still above separate; merging back cuts memory 7.4 to 4.1 and not compute). `cp006-copy-only-what-is-read`: **refuted** by 1 percent on one part (memory 1.62 against a limit of 1.6; compute 2.16 and all right held, and the ladder part held).

How the copy arm is built, and what mattered (design findings, from tuning on seeds 100 to 102 before the registered runs):
1. **The warm head is worth more than the copies.** With a random head, copy-all needs 550 steps for B3; with the head started as the most related old task's head (so the new task begins by giving that old task's answers), 75 to 160. Copying the neurons adds about a third more on top of reading them frozen (235 to 160). I did not give the separate networks a warm head, because they have no old head to start from.
2. **Copies need a small step size.** Step size 0.1 (separate networks' tuned value) on copies fails (0 of 3 seeds); 0.01 works (3 of 3). Fresh neurons next to a large copy also fail at 0.1 (0 of 3 for copy-all), but work at 0.1 next to the small copy of the relied-on neurons (cp007).
3. **Copy-all grows geometrically** (each task copies the earlier copies too), 2 to 3 times per task: 20,632 stored numbers at B4 against 2,687 for separate networks.

## 2. Reuse or warm start? (`cp002-reuse-or-warm-start`, **supported**; seeds 300 to 309)

Copy-all, B3 stage, median steps (and compute): after the real B1 and B2: 160 (1.1e9); after B1 and B2 learned on answers shuffled over questions (so their neurons carry no meaning for B3): 485 (3.5e9); after B1 and B2 with the 13 answer values permuted: 485 (3.5e9); a separate network: 475 (5.0e8). B4 is the same in all three (447, 422, 460, separate 400): B4 gains nothing from the old tasks in this learner. So the B3 gain is reuse of what B1 and B2 taught (3.0 times fewer steps than after shuffled tasks), not just starting from a larger trained network; copy-all after shuffled tasks costs 7 times a separate network for B3 and its steps are no fewer.

## 3. The whole task ladder (`cp003-ladder-copy`, **refuted**; seeds 300 to 309)

The figure to beat was about 0.65 times separate networks. In decide's ledger the separate baseline is cheap (7.61e8 for all 16 rungs, 12 rungs take 25 steps) and nothing I built gets near it.

| Arm | all right | B3 steps | compute | x separate | memory x separate | combined |
|---|---|---|---|---|---|---|
| separate (`fresh_w`) | 10/10 | 438 | 7.61e8 | 1.00 | 1.00 | 1.00 |
| read all old neurons, frozen | **0/10** | - | 2.17e10 | 28.9 | 12.9 | 22.5 |
| read the related network, frozen | **0/10** | - | 7.99e10 | 107 | 13.0 | 69.2 |
| copy related neurons, read related network | 10/10 | 585 | 4.02e10 | 54.3 | 21.7 | 41.3 |
| same, fresh neurons read own inputs only | 10/10 | 372 | 1.19e10 | 15.3 | 7.7 | 12.2 |
| copy relied-on neurons, read only them | 10/10 | 422 | 2.84e9 | 3.89 | 2.00 | 3.13 |
| same, fresh neurons at step size 0.1 | 10/10 | 522 | 2.21e9 | 2.84 | 1.85 | 2.45 |
| same, with cheaper choosing (cp008) | 10/10 | - | - | 2.52 | 1.85 | 2.25 |
| copy all hidden (seeds 300 to 302) | **0/3** | - | 6.13e10 | 78 | 48.6 | 66.3 |
| copy the last network (seeds 300 to 302) | **0/3** | - | 5.99e10 | 76 | 48.6 | 65.2 |

Copy-all and copy-the-last-network do not finish the ladder: they reach the seventh rung (`expr3`, 32 questions) with a network of about 200,000 stored numbers, spend 6e10 multiply-adds there and hit the 4,000-step cap. The two frozen-reading arms hit the 4,000-step cap on a rung: reading all old neurons fails on `equal`, `one_more`, `less` or `calc` (rungs 8 to 12), reading the related network fails on `calc`, `B2` or `B3` (my settings for them were tuned on B1..B4 and I did not retune on the ladder). Cause of the big ratios: the neurons a task reads are those of the related task, and on the ladder each task is related to the previous one, so the set to read and copy grows along the chain; per step, the new neurons and head read hundreds of old outputs.

Reference in round eight's own ledger (`ladder_ref.py`, same seeds, deepladder's `dl.py` read only): one open-weights network of 64 neurons with lessons against its 16 tuned separate networks: median 0.81 times (10 of 10 seeds right), memory 0.40 of separate, B3 90 steps against 335. So the 0.65 figure is not reproduced at 0.81 on these seeds (round eight reports 0.68 to 0.95 depending on the baseline); in that ledger the open network also has the lower memory. My ratios are in decide's ledger and are not comparable number for number: they only say that copy arms cost more than separate networks of the same kind of neuron there, where open weights (decide's `shared`) also cost 2.0 on B1..B4.

## 4. Copy less (`cp004`, `cp006`), in short

- **Copy only the relied-on neurons** (found by switching each neuron of the most related old task off and keeping those that move its answers by at least half their typical size; about 7 to 12 neurons of 60 to 240 per task on B1..B4) **and read the whole related network:** compute 3.5, memory 3.0, B3 210 steps (against copy-all 160, frozen 235). The related network is read in full by the head and the fresh neurons, which is most of the per-step cost.
- **Copy the relied-on neurons and read only them** (the head and fresh neurons see nothing else): compute 2.2, memory 1.6, B3 410 steps. Stored memory is then the copies plus the new task's own neurons.
- **Merge back** (copy all, train, give each copy back to the original when its weights moved by less than 0.5 of their size and the task is still right after a repair of at most 100 steps): memory 7.4 to 4.1, compute 10.0 to 9.3. After training, copies had moved by 0.09 to 0.34 of their own size (relative distance). At 0.5, every copy was given back at the B2 stage (10 of 10 seeds), none at B3 (10 of 10 seeds: the task was not right after the merge, even after 100 repair steps, so the merge was undone), and every copy at B4 on 8 of 10 seeds (undone on 2). At 0.05 nothing was merged.
- **Copy only the last layer** (the old answer blocks): compute 5.1, memory 4.3, B3 235 steps.

## 5. Unrelated tasks, 4, 8 and 16 (`cp005` **refuted**, `cp007` **supported**, `cp008` **refuted**, `cp009` **refuted**; seeds 300 to 304)

Different operations on the same two numbers. Each task takes only 25 to 100 steps alone, so a task is cheap and any extra work shows. Ratios against `fresh_w`:

| Tasks | read related network frozen | copy related, read related network | copy relied-on, read only them (step 0.01) | same, fresh at step 0.1 | same, cheaper choosing | same, cheaper choosing, ledger counting only used blocks | memory x separate (relied-on arm) |
|---|---|---|---|---|---|---|---|
| 4 | 4.28 | 9.85 | 6.36 | 2.74 | 2.31 | 2.26 | 1.86 |
| 8 | 7.22 | 20.5 | 10.6 | 5.94 | 3.80 | 3.51 | 2.02 |
| 16 | 23.8 | 99.6 | 23.1 | 18.8 | 9.89 | 8.92 | 1.87 |

All tasks right on 5 of 5 seeds in every cell (copy-all-hidden, 4 and 8 tasks only: 5 of 5 at 4, 3 of 3 at 8, 9.5 and 362 times separate compute, 7.5 and 100 times memory). **Does starting from a copy of unrelated neurons help, hurt, or do nothing against fresh neurons?** At the same step size it does nothing to a little harm: later tasks need 1.13 (4 and 8 tasks) to 1.20 to 1.40 (16) times the steps of fresh neurons for the arms with fresh neurons at 0.1 (cp007, cp008), and 1.2 to 3.2 times when the fresh neurons use 0.01 (cp005); only copy-all-hidden shows a gain (0.80 times the steps at 8 tasks) and pays 362 times the compute for it. **Does the ratio stay flat?** The copying itself does, the choosing does not: taking out the choosing steps (the probe over old tasks and the switching-off test, from the stage records), the ratio is 2.08, 2.33 and 2.21 at 4, 8 and 16 tasks, flat. With choosing it is 2.5, 4.8 and 14.7 (full choosing, ledger counting only used blocks) because the probe looks at every old task, so its cost per task grows with the number of tasks, and on these tiny tasks it is as large as the task itself (choosing is 18, 51 and 84 percent of the bill at 4, 8 and 16 tasks). Looking only at the four latest tasks, and switching off on 16 questions, brings it to 2.3, 3.5 and 8.9 (choosing 8, 34 and 75 percent). The ledger point (cp009) was a small part: charging only used blocks changes the 16-task ratio from 9.9 to 8.9.

Registered predictions and verdicts: `cp005` (flat within 1.3 times, above 1, all right, no help in steps, relied-on arm flat) refuted on two parts (ratio at 16 was 99.6 against a limit of 1.3 times that at 4, and the relied-on arm was 23.1 against 8.3). `cp007` (fresh neurons at the separate networks' step size need at most 0.7 of the steps; still above 1) supported. `cp008` (cheaper choosing gives under 6 at 16 and under twice the ratio at 8) refuted: 9.89, and 2.6 times the ratio at 8. `cp009` refuted: 8.92 against a limit of 6.

## 6. Memory against compute, best arm (60 parts compute to 40 parts memory; separate networks = 1.00)

| Family | Best arm that got every task right | x separate compute | x separate memory | combined | For comparison |
|---|---|---|---|---|---|
| B1..B4 | copy relied-on neurons, read only them, fresh at 0.1, cheaper choosing | 1.42 | 1.35 | 1.39 | open weights 1.99, 1.29, 1.71; copy all 10.03, 7.35, 8.96 |
| Ladder (16 tasks) | same | 2.52 | 1.85 | 2.25 | open weights in round eight's own ledger 0.81, 0.40, 0.65 (a different ledger) |
| Unrelated, 4 / 8 / 16 tasks | same | 2.31 / 3.80 / 9.89 | 1.86 / 2.02 / 1.87 | 2.13 / 3.09 / 6.68 | read related network frozen 3.93 / 7.02 / 18.9 |

No copy arm has a combined figure below 1 on any family. The best copy arm is, in effect, separate networks plus a cheap, small copy; its B3 steps are not lower than separate networks' (472 against 475 at step size 0.1).

## How sure I am

Sure of the ordering at the level of "copy-all is much faster in steps than separate networks on B3 and much more expensive in compute and memory", and of "reuse, not warm start": 10 of 10 seeds right in every arm, B3 steps for copy-all (135 to 260) never within the range of separate networks' (300 to 550); an unused-seed check (900 to 904, `verify.py`) gives copy-all B3 210, open 70, separate 450, copy-all ratio 10.3 and memory 7.7, and every claim in it held. Less sure of sizes: (a) the settings of the copy arms (step size 0.01 for copies, 16 fresh neurons, one threshold for the relied-on neurons, merge distance 0.5) were chosen on three tuning seeds on B1..B4 only and not retuned for the ladder or for unrelated tasks, while the separate networks use their own tuned values, so every copy figure is, if anything, too high; (b) **`ccopy.py` changed after `cp001`, `cp002` and `cp004` had run**: a guard (use the old head as the new head's start only when it beats a blank head on the new task, loss under ln 2) was added before the later runs. I re-ran B1..B4 on seeds 300 to 309 with the final code (tag `final` in `cache/rows_final_nested_4.json`): `fresh_w`, open and the relied-on copy are identical to the registered rows; frozen reading 2.26e9 to 2.65e9, copy-all 8.99e9 to 9.49e9, copy-all merged 7.92e9 to 6.96e9, relied-on and read related network 2.95e9 to 3.42e9, all 10 of 10 right; the conclusions do not change; (c) the ledger charges the probe and the switching-off test by an upper bound (every neuron switched off is charged one pass over the downstream blocks on 64, or 16, questions); (d) the ladder arms that read or copy whole networks fail for reasons that may partly be my settings (step size 0.03 for the frozen arms); (e) the unrelated family has only 5 seeds, the ladder reference (round eight's own learner) is run on my seeds with its stored settings, and I did not run the 16-task unrelated family for copy-all-hidden or for the last-layer arm (a single seed took over three minutes before I stopped it).

**One command, about four minutes on one core, other seeds, writes only `cache/rows_verify_nested_4.json` and does not touch the registered rows:**
`cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/copyadapt && OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 taskset -c 1 ../../../.venv/bin/python verify.py 910,911,912,913,914`
It prints B2, B3, B4 steps, compute against separate networks and memory against separate networks for separate, open weights, frozen reading, copy-all, copy related, and copy relied-on-only, on B1..B4, then five claims marked HELD or WRONG: copy-all B3 steps between 1.5 and 3 times open's and under half of separate's; copy-all compute at least 3 times separate and above open's; copy-all memory at least 3 times separate; relied-on-only memory under 1.6 and compute under 3 times separate; every arm right on every seed. I would be wrong if the first claim fails (copy-all as fast as open weights, or as slow as separate networks), or if relied-on-only copy gets below 1.0 times separate compute.

## What I would do next

1. **Make choosing cost nothing per old task.** It is the one thing that grows (2.1 to 2.3 times separate without it, flat; 14.7 with it at 16 tasks). Try: remember which old task the last new task was related to (a chain is the common case), probe two or three candidates picked by order or by recent use, or keep a tiny fixed sketch (a few answers) of each old task so relatedness is a dot product, not a regression.
2. **Copy on write.** Start frozen (compute and memory as frozen reading) and copy a neuron only when its gradient says it wants to change. That pays memory only for neurons that change, and compute only for those.
3. **Test the idea where open weights did best: a long chain** where each task contains the previous one (decide's 8-chain, 0.18 times separate with frozen reading). B1..B4 has one task (B3) that benefits; the copy arm may win elsewhere.
4. **Retune the arms** (step size per part, fresh neurons per stage, merge distance) with the same effort the separate networks got, on the ladder and on the unrelated family.
5. Count the cost of zero columns in stored copies (memory) honestly: currently masked-off columns are not counted.

## Files

`cdl.py`, `cdh.py` (copies of decide's learner and families with the column mask; I did not change decide's files), `ccopy.py` (the copy arm: `Cpy`, variants, `learn_copy`), `crun.py` (runner, resumable), `report1.py` to `report8.py` (write the registered results), `register1.py` to `register8.py`, `final_tables.py`, `tables.md`, `ladder_ref.py`, `verify.py`, `chain1.sh` to `chain9.sh` and their logs, `tune*.py` and `tune*.log` (tuning on seeds 100 to 102), `cache/rows_<tag>_<family>_<n>.json` (one row per seed and arm; tags main, less, relsub, hf, cc, pc, lad, unrel, final, verify), `cache/ladder_ref_rows.jsonl`. Experiments: `cp001` to `cp009` in `growing_networks/records/experiments.jsonl` (cp001 refuted, cp002 supported, cp003 refuted, cp004 supported, cp005 refuted, cp006 refuted, cp007 supported, cp008 refuted, cp009 refuted).

## Mistakes and caveats for the next agent

1. `pkill -f` and `kill $(pgrep -f ...)` inside a tool call match the shell running them and kill it; use the process id from `ps`. One tuning job ran twice at the start for the same reason (a duplicate, killed; the tuning log lines may be from either).
2. `ccopy.py` was edited between registered experiments (see "How sure I am", item b). Registered numbers are from the code at the time; `rows_final` reproduces the headline on the final code.
3. The first copy variants (`all`, `allhidden`, `lastnet`) read all old blocks; reading the related network only (`related`) and reading only the copies (`relsub`) came later, after the ladder showed the cost. `allhidden` and `lastnet` give identical results on B1..B4.
4. Before the merge back is trusted at 16 tasks, run it there; I only ran it on B1..B4.
