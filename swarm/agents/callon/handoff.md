# 20261216 Handoff, round thirteen: `callon` (can a later task call on an earlier task's answer? logical core 2; seeds 13200 to 13259 used)

Nothing is running. Code, logs and result rows (small json files, no weight files) are in `growing_networks/work/callon/`. Seven experiments are registered and reported in `growing_networks/records/experiments.jsonl`: `call001` refuted, `call002` refuted, `call003` supported, `call004` refuted, `call005` supported, `call006` supported, `call007` refuted (each verdict is the judge's, and the parts that failed are named in section 2).

## 1. The plain answer

**Yes, but only in a narrow way. When a later task may read just the answers of the earlier tasks, the simpler task first makes the complex task cheaper to learn than an unrelated task does on 13 of the 51 measurable links of the task bank (finding Q1 had 5 by the same test), at 1.10 times the learning compute and 1.15 times the numbers stored of separate networks. It does not make the complex task last longer except by locking, it does not raise held-back accuracy, the simpler task pays for itself in exposures on only 20 links, and along chains the saving does not clearly grow past what unrelated tasks give.**

Words used below. **Exposure**: one showing of one question with its right answer during learning (a step on 100 questions is 100 exposures). **Exposures to learn**: exposures until every training question is right. **A informs B** (the owner's definition, measured): once the simpler task A is learned, the complex task B takes fewer exposures than from nothing and than after an unrelated task. I made this a test per link: ratio of exposures B/A below 0.8, ratio B/A at least 0.1 below the ratio for the unrelated first task, and B fewer than the unrelated arm on at least 3 of 4 starts (12 starts per link). I applied the same test to the rows of finding Q1 so the counts are comparable. **Arms**, as in Q1: **A** the complex task taught to a new network; **B** the simpler task (the parent) first, then the complex task (the child); **C** an unrelated task first (Q1's choice, matched in exposures to the parent); **chain** every earlier task of a chain first. New here: **Z** a block of untaught random neurons of the size of the parent's block, then the child (it shows what mere spare readable neurons give). **Ratio B/A** is the child's exposures after the parent over its exposures alone, medians over starts; below 1 is good. **Learning compute ratio** is multiply-adds to teach parent and child on one network over the same for two separate networks (below 1 is good). **Memory ratio** is numbers stored over numbers stored for two separate networks (below 1 is good). **Durability**: share of the child's training questions still right after three fixed later tasks (`rem4`, `minus_one`, `all_same3`) were taught without practice; higher is good.

## 2. What was designed and what was found

**Designed (written before any run, `call.py` docstring).** A network is a list of blocks, one block per task taught. Block b has tanh neurons that read the inputs and every feature of all earlier blocks, and an answer head of one output neuron per answer value (one for yes-or-no). The features of a block are its hidden outputs and its answer outputs (the head's output logit through tanh). So a later neuron can read an old neuron and can read an old task's answer as if it were an input. Nothing outside the network chooses which earlier task is read: every earlier feature is connected, and learning sets the weights (a weight near zero is a closed gate). Learning rules are those of `stepping/st.py` (full-batch Adam at rate 0.1, binary cross-entropy, a task is learned when every training question is right, add 8 neurons to the new block when the loss stalls); a task, once learned, has its block locked (variant R, S, F) or nothing is locked (variant O). Starting size of the weights on old features is 0.3 times that of the inputs, scaled by the number of features (chosen on calibration seeds 13290 to 13292 on 11 links where Q1 had seen help, so I tuned first and those links flatter the learner).

| Variant | What the new block reads | Earlier blocks | Used in |
|---|---|---|---|
| R | inputs, earlier hidden neurons and earlier answers | locked | call001, 002, 003, 005, 006 |
| S | inputs and earlier answers only | locked | call004, 005, 006, 007 |
| F | inputs only (fresh and protected, finding M6) | locked | call003 control |
| O | inputs, earlier hidden neurons and earlier answers | all trainable, nothing locked | call003 |

**Found.** All numbers are medians over 12 random starts (13200 to 13211) unless said, on the 51 links of the bank that Q1 found measurable (the child alone needs at least 10 steps); the learner learned every task on every start.

| Result | Variant R (reads everything) | Variant S (reads answers only) | Finding Q1's learner (reads nothing) |
|---|---|---|---|
| Median ratio B/A (parent first over nothing first) | 0.71 | 0.89 | 1.11 |
| Median ratio C/A (unrelated task first over nothing first) | 0.77 | 0.91 | 1.07 |
| Median ratio Z/A (random untaught block first over nothing first) | 0.84 | 0.91 | not run |
| Links with B/A below 0.8 (clear saving) | 30 | 20 | 10 |
| Links with B/A above 1.25 (hurt) | 7 | 2 | 17 |
| Links where A informs B (the test above) | 6 | 13 | 5 |
| Links where B also beats the random block by the same margins | 6 | 10 | not run |
| Links where the parent pays for itself in exposures (parent plus child fewer than the child alone, on at least half the starts) | 24 | 20 | 7 |
| Learning compute ratio, median (below 1 is good) | 1.52 | 1.10 | not measured the same way |
| Memory ratio, median (below 1 is good) | 1.69 | 1.15 | not measured |
| Held-back accuracy of the child, A / B (commonest answer 0.48) | 0.57 / 0.59 | 0.57 / 0.60 | similar |
| Links where the child is memorised (held-back accuracy at most 0.1 above the commonest answer), arm A | 34 of 51 | 34 of 51 | 33 of 51 |
| Durability after three later tasks | 1.00 in A, B and C | 1.00 in A, B and C | 0.41 / 0.42 / 0.42 |

How to read the table. Reading everything (R) gives the largest raw saving (B/A 0.71) and cuts the links that get worse from 17 to 7, but the unrelated task gives 0.77 and the random untaught block gives 0.84: most of that saving is spare readable neurons, whatever they were taught (the same warning as finding Q7). Reading only answers (S) gives much less spare room (C/A 0.91, Z/A 0.91), so the 13 links where the parent clearly beats both controls are the ones where the parent's answer is a step inside the child's answer.

**Replication on fresh starts (`call006`, 40 starts 13220 to 13259) of every link of nine children chosen after the first run (selection; 9 of the 13 links informed in the first run of variant S).** Ratio B/A is the geometric mean over the 40 starts, with a 95 percent interval from bootstrapping over starts. B/C and B/Z are medians of the child's exposures after the parent over after the unrelated task and over after the random block.

| parent -> child | child's exposures to learn, medians: A / B / C / Z | ratio B/A (95% interval) | B/C | B/Z | parent pays for itself, share of starts |
|---|---|---|---|---|---|
| n_compare -> n_equal | 903 / 301 / 1053 / 903 | 0.31 (0.28 to 0.35) | 0.29 | 0.33 | 0.00 |
| count4 -> parity4 | 110 / 22 / 77 / 99 | 0.21 (0.18 to 0.25) | 0.29 | 0.22 | 0.00 |
| count6 -> parity6 | 817 / 172 / 774 / 774 | 0.22 (0.19 to 0.25) | 0.22 | 0.22 | 0.00 |
| full_rows -> any_row_full | 13128 / 2387 / 11935 / 12958 | 0.18 (0.16 to 0.19) | 0.20 | 0.18 | 0.00 |
| n_sub -> abs_diff | 143 / 66 / 132 / 121 | 0.45 (0.41 to 0.49) | 0.50 | 0.55 | 0.00 |
| count5 -> count6 | 1956 / 1118 / 1462 / 1462 | 0.59 (0.54 to 0.66) | 0.76 | 0.76 | 0.15 |
| full_rows -> has_line | 13299 / 8525 / 13981 / 12446 | 0.63 (0.57 to 0.70) | 0.61 | 0.68 | 0.00 |
| full_cols -> has_line | 13299 / 8525 / 17050 / 12446 | 0.61 (0.56 to 0.67) | 0.50 | 0.68 | 0.00 |
| beep_count4 -> faster_clip | 12910 / 8037 / 11371 / 10089 | 0.63 (0.57 to 0.69) | 0.71 | 0.80 | 0.93 |
| n_sub -> lit_diff | 2171 / 1290 / 1677 / 1354 | 0.65 (0.59 to 0.72) | 0.77 | 0.95 | 0.70 |
| count3 -> lit_diff (did not inform in the first run) | 1999 / 1591 / 1462 / 1677 | 0.82 (0.75 to 0.91) | 1.09 | 0.95 | 0.70 |
| n_compare -> faster_clip (did not inform in the first run) | 11713 / 10089 / 9490 / 10174 | 0.81 (0.73 to 0.88) | 1.06 | 0.99 | 0.55 |
| different -> parity4 (did not inform in the first run) | 110 / 104 / 99 / 110 | 0.94 (0.88 to 1.01) | 1.06 | 0.95 | 0.20 |

The 40-start replication of variant S over all 13 links of the nine chosen children: median B/A 0.59 against C/A 0.90 and Z/A 0.90; on 9 of 13 links B beats both controls by at least 0.1 of the exposures alone (the three weakest rows did not inform in the first run; they are included because they share a child with a link that did); on 11 of 13 the whole interval of B/A lies below 0.9. For variant R on the same links: B/A 0.51, C/A 0.73, Z/A 0.90, 7 of 13. `beep_count4 -> beep_count8`, `beep_count4 -> beep_sum` and `n_add -> beep_sum` informed in the first run (S, 12 starts) but were not in the replication set.

**Comparison with finding Q1 (question 3 of the brief).** On the 51 shared links, A informs B on 13 links now (variant S) against 5 in Q1 by the same test, 2 in both. New: `count5 -> count6`, `count4 -> parity4` (Q1 saw 0.55 but not clearly above its control), `count6 -> parity6`, `n_sub -> abs_diff`, `full_rows -> has_line`, `full_cols -> has_line`, `n_sub -> lit_diff`, `beep_count4 -> beep_count8`, `beep_count4 -> faster_clip`, `beep_count4 -> beep_sum`, `n_add -> beep_sum`. Lost against Q1 in both variants: `max3 -> max4`, `two_steps -> three_steps`, `same -> echo` (Q1 made these cheaper by training the shared neurons on the parent; a locked parent cannot be adapted). Links that Q1 saw hurt (17) are mostly neutral now, because the child does not retrain the parent's neurons: 7 hurt in R, 2 in S (`right3 -> right4`, `push_speed -> next_pos_pushed`).

**Where the saving sits.** By how the inputs line up, in S: 10 links with the same inputs, median B/A 0.54, 7 informs; 28 links where the parent's inputs are the first inputs of the child, median 0.89, 4 informs; 13 links with inputs shown differently, median 1.00, 2 informs. By parent size: 12 links where the parent costs more than half the child's exposures, median B/A 0.59, 7 informs; 39 links where it is smaller, median 0.93, 6 informs. Skills where nothing informed: Ordering several numbers, Other bracket shapes, Rules of motion, Yes-or-no tests, Expressions with brackets.

**Controls and the other two questions.**
* **Does reading cause it? (`call003`, supported.)** Variant F (same locked blocks, the new block cannot read): median B/A 0.98 and C/A 0.99. R gives 0.71. On 28 of 51 links R's ratio is at least 0.2 lower than F's, on 9 F is at least 0.2 lower. So reading is the cause, and part of it is spare room (call005).
* **Does the simpler task make the complex task last longer?** With earlier blocks locked, durability is exactly 1.00 for every arm, by construction (nothing is changed after a task is learned); that is not forward help from the parent. With nothing locked (O), the child after the parent is less durable: median durability 0.60 (A), 0.31 (B), 0.36 (C), median gain B minus A -0.23, on no link is the gain 0.1 or more; relearning saving 0.65 (A) against -0.26 (B). So sharing with reading made the parent's neurons carry the child, and three later tasks wiped out more. Locking is what gives durability; the parent does not.
* **Pays for itself?** In exposures, the parent plus the child cost fewer than the child alone on at least half the starts for 20 links (S) of 51; for the informs links of S it holds on `n_sub -> lit_diff` and the four beep-clip links (`beep_count4` to `beep_count8`, `faster_clip`, `beep_sum`, and `n_add -> beep_sum`), and not on the others, where the parent costs more than the saving (for example `count4 -> parity4` saves 0.79 of 110 exposures but the parent costs 352). In compute, 1.10 median (S) is not below 1.
* **Held-back accuracy.** No gain (0.57 alone, 0.60 after the parent); 34 of 51 children are learned as lists.

**Snowball on chains (`call002` for R, `call007` for S; 13 chains of 3 to 7 tasks, 12 starts; 10 have a last task needing at least 100 exposures alone).** Last task, median ratio of exposures in the chain over the same task alone: 0.69 (R) and 0.55 (S). Over the same task after one unrelated task per earlier chain task: 1.10 (R) and 1.18 (S), so unrelated tasks first saved as much or more. The saving at the last position exceeds that at the second position on 5 of 10 chains (R) and 7 of 10 (S). Best cases (S): `count3 -> count4 -> count5 -> count6` ratios 1.00, 0.75, 0.60, 0.51 (unrelated 1.00, 0.80, 0.60, 0.35); `copy -> ... -> count6` ratios 1.00, 0.92, 0.73, 0.68, 0.57, 0.45; seven tasks to `parity6` 0.28; `n_sub -> abs_diff -> within_one` 1.00, 0.37, 0.29 (unrelated 1.00, 1.08, 0.57); `and3 -> full_rows -> any_row_full` 1.00, 0.91, 0.19 (unrelated 1.00, 1.06, 0.73). Worst (S): `P1 -> two_steps -> three_steps` 1.00, 1.97, 2.85 and `B1 -> right3 -> right4` 1.00, 0.98, 1.76; reading everything is worse (4.76 at the second position of the ball-world chain). Whole-chain exposures over separate networks, S: median 0.83, largest 1.83 (ball world). Learning compute ratio of the whole chain, S: 0.80 to 6.1, median about 1.4; memory ratio 1.2 to 3.4. So the saving grows along the counting-style chains, where each task is the previous one with more items, and does not on chains where each task needs a new calculation. The registered prediction that no chain exceeds 1.5 times separate networks failed on the ball-world chain, and the prediction that the last task is cheaper than after unrelated tasks failed (counting chains: the unrelated control saves more, which I did not expect; the unrelated tasks (`plus_four`, `stones_move2`, `abs_diff`...) are unrelated by the bank's labels, but I did not check that they are unrelated in function).

**Where it still fails, and why (measured or said as a guess).**
1. *The parent's help is mostly generic.* With everything readable, a random untaught block gives 0.84 and an unrelated task 0.77 against 0.71 for the parent (measured, `call005`). Whenever a test of forward help lacks the random-block control it overstates.
2. *Tasks that need a new calculation get nothing, or get hurt.* Ball-world chain, brackets, motion: reading more adds inputs the child has to learn to ignore (measured: 4.76 times worse in R, 1.97 in S at the second position; the cause, noise from many extra input connections, is my reading; I did not test a penalty on those weights).
3. *A locked parent cannot be adapted.* `max3 -> max4`, `two_steps -> three_steps` and `same -> echo` helped in Q1, where the child retrained the parent's neurons, and do not here (measured). The two ways, reading locked parts and sharing open parts, win on different links (as finding M6 said); nothing here chooses between them.
4. *Cost.* Compute 1.10 and memory 1.15 times separate networks in S, and 1.5 to 1.7 times in R; every task gets its own answer neurons, so the number of answer neurons grows with the number of tasks (against the owner's wish for as few as possible).
5. *Answer reading helps only where the parent's answer is a step inside the child's.* The 13 informs links are counted answers extended (count4 to parity4, count5 to count6), compared numbers to equality, a row test to any-row-full, subtraction to its absolute difference, one clip count to longer clip tasks.

## 3. The tables

All per-link tables are files: `growing_networks/work/callon/out_table.md` (variant R, all 70 links, 12 starts, with Q1's ratios beside), `outS_table.md` (variant S), `out_summary.txt`, `outS_summary.txt` (counts and groups), `out2_summary.txt` (random-block control, verdicts), `out3_summary.txt` (replication and the chains for S), `outC_summary.txt` (chains for R, per chain per position). Rows: `rows_R.jsonl`, `rows_S.jsonl`, `rows_F.jsonl`, `rows_O.jsonl`, `rows_Z.jsonl`, `rows_ZS.jsonl`, `rows_Srep.jsonl`, `rows_Rrep.jsonl`, `rows_ZSrep.jsonl`, `rows_ZRrep.jsonl`, `rows_chains.jsonl`, `rows_chainsS.jsonl`.

## 4. The rule of no outside hands (the ten questions, answered for the learner in `call.py`)

1. Task named to the network only by values on its input neurons? **No.** The program says which block's head answers a question (a table; the task is not named to the network).
2. Answer neurons for a question chosen by the network's own connections? **No**, the program picks the head of the task (same hand as in Q1).
3. Every neuron switched off for a task switched off by a connection from another neuron? **Yes**, nothing is switched off; locked blocks are always on.
4. Every change while learning a written rule with its compute counted? **Yes** (add 8 neurons on stall, lock the block once learned, compute in the ledger). The order of tasks is the teacher's (allowed, ruling of 15 December).
5. Every setting the same for all tasks and fixed before the run? **Yes** (the one design number, the starting size on old features, was chosen on calibration seeds before the runs).
6. Does the learner decide for itself when a task is learned? **Yes** (every training question right, tested each step).
7. Ordinary framework code with automatic gradients, trained network saved and loaded with standard tools? **Partly**: PyTorch with autograd yes, saving and loading not done (no weight files written).
8. After loading, does the network answer every task with only the question and instruction? **No**, the head table is outside.
9. Every saving shown in seconds by running code? **No**, compute is counted by the ledger formula; seconds were logged per run but not compared with separate networks.
10. Same rules for the separate-networks comparison, and is it said whether a person picked sizes? **Yes**: arm A is the same learner with no earlier tasks, sizes by the same stall rule, nobody picked them.

**Outside hands declared, and what would remove each.** (a) The head table (which head answers which task): remove with an instruction input that describes the task and a channel scheme from section 2b (findings Q4). (b) The teacher chooses the order of tasks and says which is the parent: remove with the choosing-the-next-task rule (finding Q2 style). (c) Locking a block once learned is a rule, but "learned" is judged on every training question by the program's test, not by a neuron: remove with a neuron that reports learned. (d) Padding every task of a link to the widest input of the link: remove with the input scheme of finding Q4.

## 5. The rule that tasks must be true

Every task is a task of the bank (`bank.py`), as in finding Q1: correct arithmetic, counting, logic and rules of the ball and take-away worlds; the unrelated control tasks are the same kind. No made-up answers were taught. The random block (arm Z) is never taught anything.

## 6. How sure I am

- **Fair** that reading the earlier answers is what makes the saving (variant F gives none, 12 starts, 51 links), and **solid** that most of the raw saving in variant R is spare room (random block 0.84 against parent 0.71, same links; unrelated 0.77).
- **Fair** that A informs B on about 10 to 13 of the 51 links in variant S: 12 starts for the count, and a 40-start replication of the 9 chosen children, where 11 of 13 links keep the whole interval of B/A below 0.9. The count depends on my test (0.8, 0.1, three of four starts); thresholds chosen before the runs but not tuned.
- **Fair** that locking gives durability 1.00 and that open sharing with reading lowers it (O: 0.31 against 0.60, 51 links, 12 starts).
- **Thin** on the chain results: 10 chains, 12 starts, unrelated control not checked for functional unrelatedness; it is the part most likely to change.
- Not tested: more than two parents, a learned gate on which answers are read (idea i389), sharing the answer neurons (idea i390), games, other hidden-layer sizes, other starting sizes of the old-feature weights beyond three on 11 links.
- The tuning (init scale of old features) and the choice to try variant S were made after seeing runs; both are stated in the registrations.

## 7. The command that would show me wrong (under ten minutes, other random starts, overwrites no registered file, cleans up after itself)

```
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/callon && mkdir -p $KIROCREW_SCRATCH/cw && CH=n_equal,parity4,parity6,abs_diff,any_row_full,has_line,count6 && OMP_NUM_THREADS=1 taskset -c 2 ../../../.venv/bin/python -W ignore run.py $KIROCREW_SCRATCH/cw/S.jsonl 13270-13281 S $CH > /dev/null && OMP_NUM_THREADS=1 taskset -c 2 ../../../.venv/bin/python -W ignore runz.py $KIROCREW_SCRATCH/cw/ZS.jsonl 13270-13281 S $KIROCREW_SCRATCH/cw/S.jsonl $CH > /dev/null && ../../../.venv/bin/python verify.py $KIROCREW_SCRATCH/cw/S.jsonl $KIROCREW_SCRATCH/cw/ZS.jsonl; rm -rf $KIROCREW_SCRATCH/cw
```

It takes 33 seconds. It shows me wrong if the last line reports that the parent does not clearly beat both controls (ratio B/A at least 0.1 below both the unrelated-task and the random-block ratio) on more than a few of the listed links. I ran it once (starts 13270 to 13281, a check outside the registered runs, nothing written to the repository): the parent beat both controls on 6 of the 7 links that were measurable (`count5 -> count6` did not: 0.66 against 0.73 and 0.74; `count4 -> parity4` was too easy to measure on those starts).
