# 20261216 Handoff, round twelve: `stepping` (two-arm test on the task bank; logical core 2; seeds 12200 to 12259 used)

Nothing is running. Code, logs and result rows (small json files, no weights) are in `growing_networks/work/stepping/`. Four experiments are registered and reported: `st001-two-arm-links` (verdict refuted), `st002-chains` (supported), `st003-quick-test` (supported, weakly), `st004-replicate-candidates` (supported).

## 1. The plain answer

**The simpler task first cut the exposures for the complex task on about one link in five, not on most, and it made the complex task more durable on two links out of 51.** Across all 51 links where the complex task alone needs at least 10 steps, teaching the simpler task first needed a median of 1.11 times the exposures of starting from nothing (above 1 is worse), and an unrelated task first needed 1.07 times, so most of what looks like help is not specific to the parent. The links where the parent beats the unrelated task share one thing: **the answer of the parent, or the same hidden neurons that compute it, is read again inside the child** (same inputs, or the parent's inputs are the child's first inputs, and the child's answer is a counted or maximum or sum of the parent's), and the child is not itself a long new calculation.

Words used below. **Exposure**: one showing of one question with its right answer during learning (one training step shows every training question once, so a step on 100 questions is 100 exposures). **Exposures to learn**: exposures until every training question is right. **Arm A**: the complex task (the child) taught to a new network. **Arm B**: the simpler task (the parent) first, then the child. **Arm C**: an unrelated task of about the parent's exposures first, then the child (shows what mere earlier training does). **Ratio B/A**: the child's exposures in arm B divided by those in arm A; below 1 is good. **Forward help** H = 1 minus that ratio (section 2a of `wiki/Formal definitions.md`). **Durability**: share of the child's training questions still right after three fixed later tasks (`rem4`, `minus_one`, `all_same3`) were taught with no practice; higher is good. **Held-back accuracy**: share of the third of the child's questions kept out of training that are answered right.

## 2. What was found (numbers and how they were measured)

Registered run: 70 links of the bank (parent to child pairs from `bank.builds_on`, 12 skills of the child, children with at least 8 questions), 12 random starts each (12200 to 12211), arms A, B, C, and for 10 links a fourth arm that teaches the whole chain before the child. 51 links are measurable; for 19 the child alone needs under 10 steps, so a saving cannot show ("too easy to measure"). All figures are medians over starts unless said.

| Result (51 measurable links, 12 starts each) | Number | Good or bad |
|---|---|---|
| Median ratio B/A (parent first against nothing first) | 1.11 | slightly bad: parent first costs more on the median link |
| Median ratio C/A (unrelated task first against nothing first) | 1.07 | slightly bad: the generic cost of starting from trained neurons |
| Links with ratio B/A below 0.8 (clear saving) | 10 (2 below 0.5, 8 between 0.5 and 0.8) | |
| Links with ratio B/A above 1.25 (hurt) | 17 | |
| Links with B/A within 0.8 to 1.25 | 24 | |
| Links where B beats C by more than 0.2 of A's exposures | 10 | |
| Links where the parent plus the child cost fewer exposures in all than the child alone (pays for itself) in at least half the starts | 7 | |
| Median durability, arms A / B / C | 0.41 / 0.42 / 0.42 | all poor: three later tasks wipe out more than half |
| Links where durability in B is at least 0.1 above A | 3 (`n_mul`->`mul_add`, `two_steps`->`three_steps`, `n_sub`->`lit_diff`) | |
| Median relearning saving, A / B | 0.45 / 0.52 | |
| Links where the head start (share of the child's questions right before it is shown, B minus A) exceeds 0.1 | 9: `max3`->`max4` 0.80, `and4`->`echo` 0.33, `count4`->`count5` 0.28, `count3`->`count4` 0.25, `count5`->`count6` 0.23, `and3`->`mirror_lr` 0.18, `n_less`->`between` 0.17, `count2`->`rank_of_first` 0.17, `n_equal`->`equal3` 0.11 | |
| Links where the child is memorised in arm A (held-back accuracy at most 0.1 above always answering the commonest answer) | 33 of 51 | bad: most tasks are learned as lists, not as the rule |

**Replication on 40 new starts (12220 to 12259, `st004`).** I picked 17 children (19 parent-child pairs) where B beat C in the first run, so selection inflates the first-run figures. On the new starts the saving stayed on most of them, with 95 percent intervals for the median ratio from bootstrapping over starts:

| parent -> child | exposures to learn the child, medians: A nothing first / B parent first / C unrelated first / whole chain first | ratio B/A, geometric mean over 40 starts (95% interval) | ratio B/C | durability of the child A / B / C (medians) | durability gain B minus A, mean (95% interval) | exposures of the parent alone (median) |
|---|---|---|---|---|---|---|
| n_compare -> n_equal | 1075 / 666 / 1161 / - | 0.57 (0.50 to 0.65) | 0.58 | 0.79 / 0.84 / 0.74 | +0.03 (-0.01 to +0.07) | 1344 |
| count3 -> count4 | 154 / 132 / 165 / - | 0.86 (0.74 to 0.98) | 0.80 | 0.27 / 0.27 / 0.27 | +0.00 (-0.04 to +0.04) | 96 |
| count4 -> count5 | 504 / 441 / 504 / 388 | 0.88 (0.75 to 1.05) | 0.92 | 0.24 / 0.24 / 0.24 | +0.01 (-0.03 to +0.05) | 352 |
| count5 -> count6 | 1849 / 2300 / 2343 / 2107 | 1.14 (0.95 to 1.34) | 0.95 | 0.19 / 0.23 / 0.23 | +0.06 (+0.02 to +0.10) | 1408 |
| count4 -> parity4 | 110 / 55 / 77 / - | 0.52 (0.44 to 0.61) | 0.79 | 0.55 / 0.55 / 0.55 | -0.02 (-0.07 to +0.02) | 352 |
| different -> parity4 | 110 / 88 / 159 / - | 0.82 (0.76 to 0.90) | 0.58 | 0.73 / 0.64 / 0.73 | -0.04 (-0.09 to +0.02) | 20 |
| and3 -> and4 | 44 / 11 / 22 / 11 | 0.37 (0.30 to 0.45) | 0.55 | 0.91 / 0.91 / 0.91 | +0.01 (-0.03 to +0.05) | 24 |
| or3 -> or4 | 44 / 11 / 22 / 11 | 0.33 (0.27 to 0.39) | 0.56 | 0.91 / 0.91 / 0.91 | +0.02 (-0.02 to +0.06) | 24 |
| add3 -> add4 | 41724 / 31207 / 34969 / 31464 | 0.77 (0.71 to 0.83) | 0.94 | 0.49 / 0.48 / 0.50 | -0.02 (-0.06 to +0.02) | 6528 |
| n_sub -> abs_diff | 148 / 132 / 143 / - | 0.87 (0.76 to 1.00) | 0.87 | 0.45 / 0.55 / 0.36 | +0.14 (+0.08 to +0.19) | 368 |
| abs_diff -> within_one | 66 / 44 / 77 / 66 | 0.69 (0.58 to 0.82) | 0.66 | 0.45 / 0.45 / 0.55 | +0.03 (-0.03 to +0.08) | 328 |
| max3 -> max4 | 6925 / 3163 / 7866 / 3420 | 0.52 (0.47 to 0.57) | 0.45 | 0.32 / 0.28 / 0.36 | -0.03 (-0.07 to +0.01) | 1728 |
| n_equal -> equal3 | 1139 / 924 / 989 / - | 0.79 (0.69 to 0.91) | 0.91 | 0.83 / 0.83 / 0.81 | +0.04 (-0.01 to +0.09) | 1760 |
| and -> equal3 | 1118 / 1096 / 1247 / - | 1.06 (0.99 to 1.14) | 0.93 | 0.93 / 0.91 / 0.93 | -0.00 (-0.02 to +0.01) | 4 |
| right3 -> right4 | 53856 / 69120 / 79632 / 69984 | 1.19 (1.07 to 1.30) | 0.84 | 0.63 / 0.64 / 0.61 | +0.01 (-0.01 to +0.03) | 52366 |
| two_steps -> three_steps | 9180 / 6910 / 10965 / 3748 | 0.68 (0.60 to 0.77) | 0.60 | 0.25 / 0.37 / 0.21 | +0.14 (+0.10 to +0.17) | 16544 |
| P1 -> three_steps | 9715 / 7573 / 9562 / - | 0.70 (0.59 to 0.83) | 0.68 | 0.25 / 0.22 / 0.27 | -0.03 (-0.07 to +0.01) | 23300 |
| full_rows -> any_row_full | 12787 / 7331 / 13469 / 5115 | 0.55 (0.49 to 0.61) | 0.50 | 0.83 / 0.83 / 0.90 | -0.01 (-0.02 to +0.01) | 79872 |
| same -> mirror_lr | 16879 / 12617 / 18414 / - | 0.73 (0.63 to 0.86) | 0.73 | 0.82 / 0.83 / 0.84 | +0.00 (-0.02 to +0.03) | 20 |
| and3 -> mirror_lr | 16879 / 11935 / 14151 / - | 0.67 (0.57 to 0.79) | 0.84 | 0.82 / 0.84 / 0.85 | +0.02 (-0.00 to +0.05) | 24 |
| same -> echo | 13680 / 7524 / 9918 / - | 0.59 (0.51 to 0.68) | 0.71 | 0.91 / 0.90 / 0.91 | -0.01 (-0.03 to +0.01) | 20 |
| and4 -> echo | 13680 / 6840 / 8379 / - | 0.61 (0.52 to 0.71) | 0.91 | 0.75 / 0.73 / 0.79 | -0.03 (-0.06 to -0.00) | 64 |

`st004` verdict: the median ratio B/A over the 19 pairs is 0.75, B beats C by a median 0.20 of A's exposures, and the median durability gain is 0.00, as registered.

**The clearest case where the simple task first made the complex task both cheaper and more durable (the sentence for the owner).** Teaching the ball world's "where is the ball after two steps" first made "where is the ball after three steps" need 6,911 exposures instead of 9,180 (ratio 0.68, 95 percent interval 0.59 to 0.77, 40 starts) and kept 37 percent of its questions through three later tasks instead of 25 percent (gain +0.14, interval +0.10 to +0.17); teaching the whole chain (one step, then two steps) first made it 3,749 exposures (ratio 0.41) and 39 percent kept; an unrelated first task of equal size gave 10,965 exposures and 21 percent. **Cautions:** the earlier tasks cost 16,544 exposures themselves (43,546 for the whole chain), so the saving does not pay for itself in exposures; and the three-step task is memorised (held-back accuracy 0.0, no better than the commonest answer), so the durability is of a list, not of a rule. The second case with both gains is `n_sub`->`abs_diff` (ratio 0.87, durability +0.14, but the saving is 16 exposures).

## 3. The learner, exactly (`growing_networks/work/stepping/st.py`)

One network for every arm. One hidden layer of tanh neurons, starting with 16, **every weight always open** (nothing locked). Inputs: the bank's ordered code for each input field (a number from lo to hi is hi minus lo neurons, neuron i is +1 above lo plus i, otherwise -1; a yes-or-no input is one neuron), laid out left to right and padded with zeros to the widest task of the link, so the parent's inputs sit on the child's first input columns. Outputs: one slot per answer, **shared by value**: "the answer is 3" is the same output neuron for every task whose answer can be 3; yes-or-no answers share one neuron. A task reads and is trained on only its own slots (a table kept by the program). If a task has an input row identical to one of an earlier task of the same link and shares a slot with it (the two would contradict each other with no instruction to tell them apart: for example `P1` and `two_steps`, which ask different things of the same inputs), the later task gets private slots; this applies to links with "same inputs" and a numeric or yes-or-no answer in common and is why 'same inputs' links share fewer output neurons. Loss: binary cross-entropy with logits over the task's slots, averaged over questions. Optimiser: Adam, learning rate 0.1, full batch. One step shows every training question of the task once. A question is right when the sign of every slot is right; the task is learned when every training question is right, tested after every step. **Stall rule:** the loss is recorded every step; when it is above 0.9 times its value 20 steps earlier and the task is not learned, 8 neurons are added (incoming weights random, outgoing weights 0), Adam restarts, and the rule waits 20 steps. A task stops after 4,000 steps (1,500 for the three later tasks). The child is taught on two thirds of its questions (fixed split per start, the same in every arm); the parent, the unrelated task and the later tasks are taught on all their questions. Relearning: after the later tasks the same rule teaches the child again on the same training questions. Compute is counted as in the project's ledger. No warm-up, no practice of old tasks, no sharing test: this is deliberately the plainest learner. Settings (16 neurons, step 0.1, growth 8) were taken from the earlier round's learner and not tuned; the only calibration was learning each task alone on seeds 12290 to 12299 (`cal_all.json`), plus a three-link timing pilot on 12290 and 12291.

## 4. The table of links (all 70, all three arms, 12 starts each)

Columns: exposures to learn the child in arms A, B, C (medians); ratio B/A and C/A; forward help H(B) (median over starts of 1 minus the per-start ratio; "pays" = share of starts where parent plus child exposures are fewer than the child alone); head start (B minus A); held-back accuracy A / B with the commonest-answer share in brackets; durability A / B / C; relearning saving A / B (1 minus the exposures needed again over the exposures needed first; low values in B come partly from B needing fewer exposures the first time). "too easy to measure" = child alone needs under 10 steps. Whole-chain results (arm D) are listed in `main_summary.txt` and in section 5.

| parent -> child | child's skill | kind of link; how inputs line up | questions | exposures to learn child: A / B / C (medians) | ratio B/A; C/A | forward help H(B) median per start; pays for itself (share of starts) | head start Z (B minus A, share of questions right before shown) | held-back accuracy A / B (commonest answer) | durability A / B / C | relearning saving A / B | class |
|---|---|---|---|---|---|---|---|---|---|---|---|
| beep_count4 -> beep_count8 (C: half6) | Clips of beeps | builds; parent's inputs are the first inputs of the child | 256 | 27189 / 38304 / 24710 | 1.41; 0.91 | -0.42; 0.33 | 0.03 | 0.30 / 0.31 (0.49) | 0.35 / 0.31 / 0.28 | 0.46 / 0.48 | hurts |
| beep_count4 -> beep_sum (C: half6) | Clips of beeps | compose (parent is an input of the finishing task); parent's inputs are the first inputs of the child | 256 | 21290 / 41040 / 24026 | 1.93; 1.13 | -0.70; 0.17 | -0.00 | 0.34 / 0.35 (0.42) | 0.26 / 0.29 / 0.25 | -0.05 / 0.64 | hurts |
| n_add -> beep_sum (C: n_less) | Clips of beeps | compose (parent is the finishing task); inputs shown differently | 256 | 26676 / 40014 / 33430 | 1.50; 1.25 | -0.53; 0.08 | 0.10 | 0.34 / 0.35 (0.42) | 0.30 / 0.35 / 0.24 | 0.44 / 0.64 | hurts |
| same -> echo (C: or3) | Clips of beeps | compose (parent is an input of the finishing task); parent's inputs are the first inputs of the child | 256 | 15732 / 6840 / 10773 | 0.43; 0.68 | 0.49; 0.92 | 0.00 | 0.93 / 0.93 (0.93) | 0.92 / 0.90 / 0.92 | 0.82 / 0.64 | helps a lot |
| and4 -> echo (C: n_plus_one) | Clips of beeps | compose (parent is the finishing task); parent's inputs are the first inputs of the child | 256 | 15732 / 6156 / 6584 | 0.39; 0.42 | 0.58; 0.92 | 0.33 | 0.93 / 0.93 (0.93) | 0.77 / 0.79 / 0.77 | 0.66 / 0.24 | helps a lot |
| beep_count4 -> faster_clip (C: half6) | Clips of beeps | compose (parent is an input of the finishing task); parent's inputs are the first inputs of the child | 256 | 12398 / 21802 / 12141 | 1.76; 0.98 | -0.84; 0.00 | -0.09 | 0.47 / 0.44 (0.48) | 0.46 / 0.44 / 0.39 | -0.00 / 0.66 | hurts |
| n_compare -> faster_clip (C: B1) | Clips of beeps | compose (parent is the finishing task); inputs shown differently | 256 | 11286 / 25137 / 23854 | 2.23; 2.11 | -1.38; 0.08 | 0.05 | 0.47 / 0.49 (0.48) | 0.47 / 0.49 / 0.52 | 0.18 / 0.57 | hurts |
| n_compare -> n_equal (C: B1) | Comparing small numbers | builds; same inputs | 64 | 968 / 580 / 860 | 0.60; 0.89 | 0.40; 0.00 | -0.07 | 0.81 / 0.81 (0.86) | 0.81 / 0.84 / 0.76 | 0.44 / 0.19 | helps a little |
| n_compare -> n_less (C: B1) | Comparing small numbers | builds; same inputs | 64 | 172 / 86 / 301 | 0.50; 1.75 | 0.37; 0.00 | -0.02 | 0.95 / 0.98 (0.57) | 0.72 / 0.63 / 0.80 | -0.17 / -1.12 | too easy to measure |
| count2 -> count3 (C: plus_three) | Counting switches | builds; parent's inputs are the first inputs of the child | 8 | 25 / 28 / 30 | 1.10; 1.20 | -0.07; 0.00 | 0.12 | 0.00 / 0.00 (0.00) | 0.40 / 0.30 / 0.40 | 0.17 / 0.33 | too easy to measure |
| count3 -> count4 (C: stones_move2) | Counting switches | builds; parent's inputs are the first inputs of the child | 16 | 165 / 116 / 143 | 0.70; 0.87 | 0.21; 0.17 | 0.25 | 0.00 / 0.10 (0.20) | 0.18 / 0.27 / 0.32 | 0.27 / 0.24 | helps a little |
| count4 -> count5 (C: abs_diff) | Counting switches | builds; parent's inputs are the first inputs of the child | 32 | 504 / 452 / 441 | 0.90; 0.88 | 0.16; 0.08 | 0.28 | 0.18 / 0.32 (0.27) | 0.26 / 0.21 / 0.24 | 0.44 / 0.22 | no change |
| count5 -> count6 (C: rank_of_first) | Counting switches | builds; parent's inputs are the first inputs of the child | 64 | 1870 / 1570 / 2494 | 0.84; 1.33 | 0.16; 0.00 | 0.23 | 0.67 / 0.62 (0.31) | 0.28 / 0.30 / 0.27 | 0.38 / 0.41 | no change |
| count3 -> exactly_two3 (C: stones_move2) | Counting switches | builds; same inputs | 8 | 10 / 10 / 12 | 1.00; 1.25 | 0.00; 0.00 | 0.06 | 0.33 / 0.33 (0.33) | 0.60 / 0.80 / 0.60 | 0.00 / 0.65 | too easy to measure |
| count6 -> half6 (C: mul_check) | Counting switches | builds; same inputs | 64 | 150 / 129 / 236 | 0.86; 1.57 | 0.07; 0.00 | 0.00 | 0.98 / 1.00 (0.67) | 0.44 / 0.55 / 0.56 | -1.29 / -1.67 | too easy to measure |
| count3 -> majority3 (C: stones_move2) | Counting switches | builds; same inputs | 8 | 5 / 8 / 8 | 1.50; 1.50 | 0.00; 0.00 | -0.12 | 0.67 / 0.67 (0.33) | 0.80 / 0.80 / 0.80 | 0.00 / 0.50 | too easy to measure |
| count5 -> majority5 (C: rank_of_first) | Counting switches | builds; same inputs | 32 | 63 / 42 / 126 | 0.67; 2.00 | 0.10; 0.00 | -0.11 | 0.82 / 1.00 (0.36) | 0.52 / 0.60 / 0.57 | -0.10 / -0.83 | too easy to measure |
| count4 -> parity4 (C: abs_diff) | Counting switches | builds; same inputs | 16 | 110 / 60 / 66 | 0.55; 0.60 | 0.33; 0.00 | 0.00 | 0.20 / 0.40 (0.40) | 0.55 / 0.50 / 0.55 | 0.27 / 0.07 | helps a little |
| different -> parity4 (C: and3) | Counting switches | compose (parent is the finishing task); parent's inputs are the first inputs of the child | 16 | 110 / 88 / 160 | 0.80; 1.45 | 0.16; 0.42 | 0.00 | 0.20 / 0.20 (0.40) | 0.64 / 0.64 / 0.64 | 0.55 / 0.60 | no change |
| count6 -> parity6 (C: mul_check) | Counting switches | builds; same inputs | 64 | 817 / 1182 / 1419 | 1.45; 1.74 | -0.26; 0.00 | 0.02 | 0.36 / 0.76 (0.45) | 0.59 / 0.66 / 0.62 | 0.34 / 0.50 | hurts |
| B1 -> B2 (C: n_compare) | Expressions with brackets | builds; parent's inputs are the first inputs of the child | 243 | 35640 / 37827 / 38799 | 1.06; 1.09 | -0.10; 0.33 | 0.00 | 0.31 / 0.31 (0.31) | 0.40 / 0.37 / 0.36 | 0.86 / 0.84 | no change |
| full_rows -> any_row_full (C: mid4) | Grid pictures | builds; same inputs | 512 | 11764 / 8354 / 12788 | 0.71; 1.09 | 0.35; 0.00 | -0.04 | 0.96 / 0.97 (0.67) | 0.86 / 0.85 / 0.92 | 0.41 / 0.45 | helps a little |
| and3 -> full_cols (C: different) | Grid pictures | compose (parent is an input of the finishing task); parent's inputs are the first inputs of the child | 512 | 35464 / 41943 / 41602 | 1.18; 1.17 | -0.18; 0.33 | 0.00 | 0.90 / 0.88 (0.67) | 0.30 / 0.35 / 0.29 | 0.09 / 0.01 | no change |
| count3 -> full_cols (C: stones_move2) | Grid pictures | compose (parent is the finishing task); parent's inputs are the first inputs of the child | 512 | 36658 / 53537 / 54730 | 1.46; 1.49 | -0.38; 0.00 | 0.07 | 0.88 / 0.86 (0.67) | 0.30 / 0.32 / 0.32 | 0.08 / 0.44 | hurts |
| and3 -> full_rows (C: different) | Grid pictures | compose (parent is an input of the finishing task); parent's inputs are the first inputs of the child | 512 | 42796 / 38874 / 40408 | 0.91; 0.94 | -0.07; 0.33 | 0.00 | 0.88 / 0.86 (0.67) | 0.36 / 0.35 / 0.41 | -0.16 / 0.07 | no change |
| count3 -> full_rows (C: stones_move2) | Grid pictures | compose (parent is the finishing task); parent's inputs are the first inputs of the child | 512 | 37340 / 48592 / 53366 | 1.30; 1.43 | -0.35; 0.08 | 0.03 | 0.88 / 0.86 (0.67) | 0.40 / 0.36 / 0.36 | 0.10 / 0.31 | hurts |
| full_rows -> has_line (C: mid4) | Grid pictures | builds; same inputs | 512 | 12617 / 16368 / 13810 | 1.30; 1.09 | -0.10; 0.00 | -0.03 | 0.87 / 0.89 (0.51) | 0.79 / 0.78 / 0.81 | 0.32 / 0.30 | hurts |
| full_cols -> has_line (C: B2) | Grid pictures | builds; same inputs | 512 | 13810 / 20119 / 14834 | 1.46; 1.07 | -0.49; 0.00 | -0.03 | 0.88 / 0.88 (0.51) | 0.79 / 0.79 / 0.79 | 0.17 / 0.53 | hurts |
| count3 -> lit_diff (C: stones_move2) | Grid pictures | compose (parent is an input of the finishing task); parent's inputs are the first inputs of the child | 64 | 1828 / 2021 / 2086 | 1.11; 1.14 | -0.02; 0.25 | 0.02 | 0.60 / 0.43 (0.24) | 0.38 / 0.31 / 0.42 | 0.65 / 0.64 | no change |
| n_sub -> lit_diff (C: n_less) | Grid pictures | compose (parent is the finishing task); inputs shown differently | 64 | 2064 / 2042 / 2193 | 0.99; 1.06 | -0.01; 0.17 | 0.02 | 0.62 / 0.64 (0.24) | 0.44 / 0.58 / 0.43 | 0.57 / 0.71 | no change |
| count3 -> lit_less (C: stones_move2) | Grid pictures | compose (parent is an input of the finishing task); parent's inputs are the first inputs of the child | 64 | 150 / 215 / 194 | 1.43; 1.29 | -0.32; 0.00 | 0.11 | 0.98 / 0.95 (0.67) | 0.79 / 0.78 / 0.77 | 0.22 / 0.40 | too easy to measure |
| n_less -> lit_less (C: n_sub) | Grid pictures | compose (parent is the finishing task); inputs shown differently | 64 | 172 / 387 / 215 | 2.25; 1.25 | -1.00; 0.00 | -0.02 | 1.00 / 0.90 (0.67) | 0.83 / 0.76 / 0.74 | 0.40 / 0.52 | too easy to measure |
| same -> mirror_lr (C: or3) | Grid pictures | compose (parent is an input of the finishing task); parent's inputs are the first inputs of the child | 512 | 15174 / 12958 / 17732 | 0.85; 1.17 | 0.24; 0.67 | 0.00 | 0.98 / 0.96 (0.88) | 0.82 / 0.82 / 0.84 | 0.59 / 0.51 | no change |
| and3 -> mirror_lr (C: count2) | Grid pictures | compose (parent is the finishing task); parent's inputs are the first inputs of the child | 512 | 15174 / 12276 / 13981 | 0.81; 0.92 | 0.15; 0.67 | 0.18 | 0.98 / 0.99 (0.88) | 0.82 / 0.82 / 0.83 | 0.59 / 0.46 | no change |
| and -> and3 (C: majority3) | Logic on more inputs | builds; parent's inputs are the first inputs of the child | 8 | 10 / 10 / 10 | 1.00; 1.00 | 0.00; 0.25 | 0.12 | 0.33 / 0.50 (1.00) | 0.80 / 0.90 / 0.80 | 0.58 / 0.83 | too easy to measure |
| and3 -> and4 (C: count2) | Logic on more inputs | builds; parent's inputs are the first inputs of the child | 16 | 38 / 11 / 22 | 0.29; 0.57 | 0.75; 0.58 | 0.31 | 0.60 / 0.80 (1.00) | 0.82 / 0.91 / 0.91 | 0.63 / -0.50 | too easy to measure |
| or3 -> none3 (C: count2) | Logic on more inputs | builds; same inputs | 8 | 10 / 10 / 8 | 1.00; 0.75 | 0.37; 0.00 | 0.19 | 0.67 / 0.83 (0.67) | 0.90 / 0.80 / 0.80 | 0.90 / 0.50 | too easy to measure |
| or -> or3 (C: majority3) | Logic on more inputs | builds; parent's inputs are the first inputs of the child | 8 | 15 / 10 / 15 | 0.67; 1.00 | 0.00; 0.25 | 0.12 | 0.67 / 0.67 (0.67) | 0.80 / 0.80 / 0.80 | 0.67 / 0.50 | too easy to measure |
| or3 -> or4 (C: count2) | Logic on more inputs | builds; parent's inputs are the first inputs of the child | 16 | 44 / 11 / 28 | 0.25; 0.62 | 0.67; 0.50 | 0.31 | 0.60 / 1.00 (1.00) | 0.91 / 0.91 / 0.91 | 0.78 / 0.83 | too easy to measure |
| n_sub -> abs_diff (C: n_less) | Longer arithmetic | builds; same inputs | 16 | 143 / 121 / 176 | 0.85; 1.23 | 0.12; 0.00 | -0.06 | 0.00 / 0.00 (0.20) | 0.41 / 0.45 / 0.45 | 0.56 / 0.55 | no change |
| n_add -> add3 (C: n_less) | Longer arithmetic | builds; parent's inputs are the first inputs of the child | 64 | 2580 / 3634 / 2709 | 1.41; 1.05 | -0.39; 0.17 | 0.02 | 0.21 / 0.19 (0.14) | 0.15 / 0.19 / 0.13 | 0.51 / 0.72 | hurts |
| add3 -> add4 (C: lit_diff) | Longer arithmetic | builds; parent's inputs are the first inputs of the child | 256 | 38048 / 30780 / 33430 | 0.81; 0.88 | 0.14; 0.42 | 0.03 | 0.78 / 0.73 (0.14) | 0.48 / 0.44 / 0.52 | 0.82 / 0.84 | no change |
| n_add -> addsub (C: n_less) | Longer arithmetic | builds; parent's inputs are the first inputs of the child | 64 | 2537 / 3290 / 2623 | 1.30; 1.03 | -0.36; 0.33 | 0.01 | 0.17 / 0.12 (0.10) | 0.23 / 0.28 / 0.19 | 0.61 / 0.52 | hurts |
| n_mul -> mul3 (C: n_less) | Longer arithmetic | builds; parent's inputs are the first inputs of the child | 64 | 2128 / 2000 / 2279 | 0.94; 1.07 | 0.07; 0.50 | 0.02 | 0.48 / 0.55 (0.55) | 0.28 / 0.30 / 0.33 | 0.51 / 0.43 | no change |
| n_mul -> mul_add (C: n_less) | Longer arithmetic | builds; parent's inputs are the first inputs of the child | 64 | 2774 / 3032 / 2816 | 1.09; 1.02 | 0.06; 0.42 | 0.00 | 0.14 / 0.19 (0.10) | 0.15 / 0.27 / 0.19 | 0.45 / 0.56 | no change |
| n_sub -> sub3 (C: n_less) | Longer arithmetic | builds; parent's inputs are the first inputs of the child | 64 | 2537 / 5010 / 2451 | 1.97; 0.97 | -1.10; 0.17 | 0.01 | 0.19 / 0.14 (0.10) | 0.21 / 0.28 / 0.23 | 0.56 / 0.71 | hurts |
| n_less -> between (C: n_sub) | Ordering several numbers | compose (parent is an input of the finishing task); inputs shown differently | 64 | 580 / 882 / 602 | 1.52; 1.04 | -0.49; 0.00 | 0.17 | 0.90 / 0.95 (0.95) | 0.81 / 0.83 / 0.81 | 0.46 / 0.55 | hurts |
| and -> between (C: majority3) | Ordering several numbers | compose (parent is the finishing task); inputs shown differently | 64 | 516 / 580 / 624 | 1.12; 1.21 | -0.11; 0.25 | -0.05 | 0.90 / 0.95 (0.95) | 0.93 / 0.93 / 0.94 | 0.76 / 0.74 | no change |
| n_equal -> equal3 (C: parity6) | Ordering several numbers | compose (parent is an input of the finishing task); inputs shown differently | 64 | 1290 / 924 / 1118 | 0.72; 0.87 | 0.24; 0.00 | 0.11 | 0.90 / 0.90 (0.95) | 0.81 / 0.80 / 0.83 | 0.44 / 0.39 | helps a little |
| and -> equal3 (C: majority3) | Ordering several numbers | compose (parent is the finishing task); inputs shown differently | 64 | 1032 / 1247 / 1161 | 1.21; 1.12 | 0.00; 0.42 | -0.03 | 0.90 / 0.90 (0.95) | 0.92 / 0.92 / 0.93 | 0.76 / 0.78 | no change |
| max3 -> largest_is_first (C: n_equal) | Ordering several numbers | builds; same inputs | 64 | 344 / 366 / 452 | 1.06; 1.31 | -0.18; 0.00 | -0.04 | 0.86 / 0.90 (0.52) | 0.63 / 0.69 / 0.66 | -0.33 / -0.36 | too easy to measure |
| n_max -> max3 (C: sub_check) | Ordering several numbers | builds; inputs shown differently | 64 | 838 / 1010 / 1032 | 1.21; 1.23 | -0.26; 0.00 | 0.08 | 0.76 / 0.62 (0.60) | 0.20 / 0.21 / 0.28 | 0.00 / 0.35 | no change |
| max3 -> max4 (C: n_equal) | Ordering several numbers | builds; parent's inputs are the first inputs of the child | 256 | 6070 / 3249 / 7780 | 0.54; 1.28 | 0.30; 0.42 | 0.80 | 0.98 / 0.98 (0.68) | 0.30 / 0.33 / 0.31 | 0.11 / -0.25 | helps a little |
| n_less -> rank_of_first (C: n_sub) | Ordering several numbers | compose (parent is an input of the finishing task); inputs shown differently | 64 | 731 / 774 / 838 | 1.06; 1.15 | -0.10; 0.00 | 0.05 | 0.67 / 0.60 (0.43) | 0.48 / 0.48 / 0.51 | 0.11 / 0.10 | no change |
| count2 -> rank_of_first (C: plus_three) | Ordering several numbers | compose (parent is the finishing task); inputs shown differently | 64 | 666 / 860 / 774 | 1.29; 1.16 | -0.15; 0.00 | 0.17 | 0.64 / 0.62 (0.43) | 0.41 / 0.42 / 0.40 | -0.03 / 0.12 | hurts |
| B1 -> mid4 (C: n_compare) | Other bracket shapes | builds; inputs shown differently | 432 | 59328 / 70416 / 53712 | 1.19; 0.91 | -0.18; 0.33 | 0.08 | 0.57 / 0.53 (0.46) | 0.45 / 0.37 / 0.42 | 0.68 / 0.70 | no change |
| B1 -> right3 (C: n_compare) | Other bracket shapes | builds; parent's inputs are the first inputs of the child | 243 | 35802 / 41067 / 35802 | 1.15; 1.00 | -0.11; 0.33 | 0.00 | 0.34 / 0.34 (0.35) | 0.37 / 0.35 / 0.37 | 0.82 / 0.82 | no change |
| right3 -> right4 (C: beep_count8) | Other bracket shapes | builds; inputs shown differently | 432 | 57456 / 78624 / 81792 | 1.37; 1.42 | -0.36; 0.00 | 0.00 | 0.60 / 0.52 (0.47) | 0.59 / 0.65 / 0.65 | 0.73 / 0.79 | hurts |
| push_speed -> next_pos_pushed (C: largest_is_first) | Rules of motion | builds; inputs shown differently | 300 | 48700 / 54800 / 50000 | 1.13; 1.03 | 0.01; 0.50 | 0.00 | 0.40 / 0.39 (0.04) | 0.10 / 0.10 / 0.11 | 0.30 / 0.44 | no change |
| two_steps -> three_steps (C: max4) | Rules of motion | compose (parent is an input of the finishing task); same inputs | 76 | 12036 / 7599 / 9154 | 0.63; 0.76 | 0.35; 0.00 | 0.00 | 0.00 / 0.00 (0.00) | 0.21 / 0.31 / 0.24 | 0.88 / 0.78 | helps a little |
| P1 -> three_steps (C: has_line) | Rules of motion | compose (parent is the finishing task); same inputs | 76 | 10302 / 7548 / 8644 | 0.73; 0.84 | 0.22; 0.00 | 0.00 | 0.00 / 0.00 (0.00) | 0.32 / 0.22 / 0.25 | 0.91 / 0.86 | helps a little |
| P1 -> two_steps (C: has_line) | Rules of motion | compose (parent is the finishing task); same inputs | 88 | 10472 / 9381 / 10296 | 0.90; 0.98 | 0.09; 0.00 | 0.00 | 0.00 / 0.00 (0.02) | 0.25 / 0.24 / 0.35 | 0.87 / 0.69 | no change |
| rem3 -> stones_misere2 (C: within_one) | Take-away games | builds; inputs shown differently | 12 | 52 / 16 / 60 | 0.31; 1.15 | 0.70; 0.00 | 0.67 | 0.00 / 0.38 (0.12) | 0.25 / 0.25 / 0.12 | -0.31 / -2.00 | too easy to measure |
| stones_move2 -> stones_win2 (C: majority5) | Take-away games | builds; same inputs | 12 | 32 / 24 / 64 | 0.75; 2.00 | 0.25; 0.00 | 0.04 | 0.50 / 0.62 (0.50) | 0.44 / 0.44 / 0.38 | -0.10 / -1.00 | too easy to measure |
| rem3 -> stones_win2 (C: within_one) | Take-away games | builds; inputs shown differently | 12 | 32 / 32 / 32 | 1.00; 1.00 | 0.15; 0.00 | -0.04 | 0.50 / 0.50 (0.50) | 0.62 / 0.44 / 0.38 | 0.00 / -0.88 | too easy to measure |
| add3 -> add3_check (C: lit_diff) | Yes-or-no tests on arithmetic | builds; parent's inputs are the first inputs of the child | 640 | 20923 / 57004 / 35654 | 2.72; 1.70 | -1.50; 0.08 | -0.03 | 0.97 / 0.97 (0.90) | 0.80 / 0.84 / 0.76 | 0.38 / 0.70 | hurts |
| n_sub -> diff_at_least_2 (C: n_less) | Yes-or-no tests on arithmetic | builds; same inputs | 16 | 38 / 33 / 60 | 0.86; 1.57 | 0.12; 0.00 | -0.03 | 0.90 / 1.00 (0.80) | 0.73 / 0.82 / 0.82 | 0.45 / 0.58 | too easy to measure |
| n_mul -> mul_check (C: abs_diff) | Yes-or-no tests on arithmetic | builds; parent's inputs are the first inputs of the child | 160 | 4280 / 3906 / 4494 | 0.91; 1.05 | 0.11; 0.58 | 0.06 | 0.90 / 0.91 (0.91) | 0.87 / 0.85 / 0.82 | 0.48 / 0.44 | no change |
| n_sub -> sub_check (C: n_less) | Yes-or-no tests on arithmetic | builds; parent's inputs are the first inputs of the child | 112 | 2062 / 2288 / 3000 | 1.11; 1.45 | -0.15; 0.17 | -0.03 | 0.74 / 0.76 (0.82) | 0.73 / 0.74 / 0.69 | 0.29 / 0.39 | no change |
| abs_diff -> within_one (C: n_mul) | Yes-or-no tests on arithmetic | builds; same inputs | 16 | 66 / 44 / 55 | 0.67; 0.83 | 0.42; 0.00 | 0.00 | 0.40 / 0.60 (0.60) | 0.45 / 0.41 / 0.50 | -0.31 / -0.50 | too easy to measure |


## 5. What the helpful links share (51 measurable links, 12 starts; `growing_networks/work/stepping/main_summary.txt` has every grouping)

| Grouping | Links | Median ratio B/A | Median ratio C/A | Links with B/A below 0.8 | Links with B/A above 1.25 |
|---|---|---|---|---|---|
| Inputs the same as the parent's | 10 | 0.79 | 1.03 | 5 | 3 |
| Parent's inputs are the child's first inputs | 28 | 1.08 | 1.05 | 4 | 9 |
| Inputs shown differently | 13 | 1.21 | 1.15 | 1 | 5 |
| Child alone needs 100 to 1,000 exposures | 12 | 0.98 | 1.15 | 3 | 3 |
| Child alone needs at least 10,000 exposures | 26 | 1.16 | 1.05 | 5 | 11 |
| Parent's exposures alone at most half the child's | 39 | 1.12 | 1.07 | 4 | 14 |
| Parent's exposures alone over half the child's | 12 | 0.79 | 1.03 | 6 | 3 |
| Kind `builds` | 27 | 1.11 | 1.05 | 5 | 9 |
| Kind `compose`, parent is an input of the finishing task | 11 | 1.06 | 1.04 | 3 | 3 |
| Kind `compose`, parent is the finishing task | 13 | 1.12 | 1.16 | 2 | 5 |

Reading. **The kind of link in the bank does not predict help**: the three kinds all sit near 1.1. Two things do. (1) The child asks about the same inputs as the parent, or is the parent's task with more items (`or3`->`or4`, `and3`->`and4`, `max3`->`max4`, `count4`->`parity4`), so the parent's hidden neurons and output neurons are read again. (2) The parent is not much easier than the child: where the parent alone needs over half the child's exposures the median ratio is 0.79, against 1.12 where the parent is the much smaller task. Links where a small easy parent leads to a long new calculation (`n_add`->`add3`, `n_sub`->`sub3`, `add3`->`add3_check`, `beep_count4`->`beep_sum`, `n_compare`->`faster_clip`, `B1`->`B2`, `B1`->`right3`) get no help or are hurt: the child needs hidden neurons the parent does not have, as finding B2 said, and neurons tuned to the parent are harder to move than fresh random ones. Any earlier training costs about 7 percent more exposures than none (arm C, median 1.07), and the parent has to earn that back.

**Durability.** Median durability across the 51 links is 0.41 with nothing first, 0.42 with the parent first and 0.42 with an unrelated task first. The parent raised it by at least 0.1 on three links of 51, and on the 40 new starts by +0.14 on two links (`two_steps`->`three_steps`, `n_sub`->`abs_diff`). The owner's picture of piano theory making the piece "held at a deeper level" is **not** seen in general: after three later tasks with no practice, the child is mostly lost whatever came first.

**Relearning saving** is lower after a parent than from nothing on most replicated links. This is partly arithmetic: the parent made the first learning shorter, so there is less to save the second time. It is not evidence of poorer memory.

## 6. Longer chains (`st002`; 7 chains in the registered run, 10 chain ends in the replication)

In the 12-start run the whole chain first needed fewer exposures than the parent alone on every one of the seven chains (ratio whole chain over parent alone: median 0.86). The note stored in the experiment record says "5 of 7"; that was a slip, the count is 7 of 7. On the 40 new starts the whole chain beats the parent alone on five of ten chain ends and is worse on two (`abs_diff`->`within_one`, `right3`->`right4`). Ratio of the whole chain to nothing first, on the 40 new starts: `or3`->`or4` 0.39, `and3`->`and4` 0.39, `two_steps`->`three_steps` 0.41, `full_rows`->`any_row_full` 0.45, `max3`->`max4` 0.54, `add3`->`add4` 0.76, `count4`->`count5` 0.83, `count5`->`count6` 1.06, `right3`->`right4` 1.25. So three in a row helps four in a row for logic with more inputs, taking the maximum, grid rows and ball-world steps, and fails for bracket sums.

## 7. The quick test against the map (findings O1 and P1's test; `st003`)

The test: before teaching the child, 16 of its training questions are answered once with no training (copy loss), and a fresh answer head is trained 5 steps on the frozen neuron outputs of those 16 and judged on 16 others (probe loss). "Alarm" = probe loss after the parent under 0.8 times the probe loss of an untaught network of the same start, on at least half the starts. "Helped" = measured ratio B/A below 0.8.

| Predictor | Hits (alarm, helped) | False alarms (alarm, not helped) | Misses (quiet, helped) | Correct quiet |
|---|---|---|---|---|
| Probe loss under 0.8 times untaught | 7 | 24 | 3 | 17 |
| Finding P1's absolute rule (copy or probe loss under 0.2 ln 2 = 0.139) | 0 | 0 | 10 | 41 |
| Bank map (every link builds on its parent, so help predicted on all 51) | 10 | 41 | 0 | 0 |

The rank correlation across the 51 links between how much the parent lowered the probe loss and the measured saving is 0.18: weak. The absolute rule is never met, because the child's answer head is new and 5 steps cannot fit it. **The quick test does not tell beforehand which links help in this learner, and the bank map over-predicts (41 of 51 false alarms).** The rule of section 5 (same inputs or same items, parent not much easier than the child) was found after the fact and is untested on new links.

## 8. The rule of no outside hands (the ten questions of section 0 of `wiki/Formal definitions.md`)

1. Task named to the network only by input values: **no**. There is no instruction; tasks are told apart by their input layout, and two tasks with identical inputs and shared answers would contradict each other, so the code gives the later one private answer neurons (an outside decision).
2. Answer neurons chosen by the network: **no**; the program looks up each task's answer neurons by its name.
3. Every switched-off neuron switched off by a connection: **met**, nothing is switched off.
4. Every change while learning a written rule with compute counted: **yes** (stall rule, stop rule).
5. Every setting the same for all tasks and fixed before the run: **yes** (16 neurons, step 0.1, growth 8, window 20, factor 0.9).
6. The learner decides when a task is learned: **yes** (every training question right). The program says when a task begins and ends, which the owner allowed on 15 December.
7. Ordinary framework code with automatic gradients: **yes** (PyTorch, `torch.optim.Adam`). Saving and loading with standard tools: not done.
8. Answers with only the question and instruction after loading: not tested.
9. Savings shown in seconds: **no**; compute is counted by formula. Exposures are counted exactly.
10. Separate networks as comparison: not used; arm A is a new network of the same design and rules. No person chose tasks case by case: the unrelated task is picked by a rule (bank task of different skill, no builds-on relation to parent or child, closest alone-exposures to the parent's).

## 9. The rule that tasks must be true

Every task comes from `growing_networks/work/taskbank/bank.py`, which computes each answer two independent ways (its `check_bank.py`); arithmetic and logic are correct, and the ball-world steps follow constant-speed motion with walls left out, as the bank states. No control with made-up answers was used. Arm C teaches a true, unrelated task. No false answer was taught to any network.

## 10. How sure I am

- **High** that with this plain learner the parent first costs no less than nothing first on the median link (1.11, 51 links, 12 starts) and that an unrelated first task costs about 7 percent more.
- **High** that the nine strongest links keep their saving on fresh starts (95 percent intervals exclude 1 for `or3`->`or4`, `and3`->`and4`, `count4`->`parity4`, `max3`->`max4`, `full_rows`->`any_row_full`, `n_compare`->`n_equal`, `same`->`echo`, `two_steps`->`three_steps`, `abs_diff`->`within_one`) and that B beats C there. They were picked after the first run, but the 40 starts are new, so the interval is not inflated by the pick.
- **Low to medium** on durability. The one learner and the three later tasks (`rem4`, `minus_one`, `all_same3`, which share answer neurons with the counting and logic children and so interfere hard) shape it. Two links show a clear gain; I did not vary the later tasks.
- **Low** on any claim about understanding: 33 of 51 children are memorised in arm A (held-back accuracy no better than the commonest answer plus 0.1), so a saving in exposures here is not shown to be a saving in understanding. The world-model score was not measured.
- **Resolution:** 19 links have a child that alone needs under 10 steps and cannot show a saving at a resolution of one step; `or3`->`or4` and `and3`->`and4` (ratios 0.33 and 0.37 on 44 exposures, 4 steps against 1.5) are in the same range and should be read with that unit.
- The held-back figures use a third of the child's questions (3 to 170 questions), so they are lumpy for children under 16 questions.
- The learner was not tuned for the two-arm test. A learner with sharing rules or one that can stack new neurons on old ones might behave differently.
- My registered prediction for `st001` was refuted on two of five parts (median ratio below 0.95; at least 30 percent of links helped): I expected more help than there was.

## 11. What I would do next

1. Teach the three later tasks in other orders and with disjoint answer neurons, to see whether the durability gain of `two_steps`->`three_steps` and `n_sub`->`abs_diff` comes from the parent or from less interference.
2. Test the after-the-fact rule of section 5 on bank tasks not used here, with the quick test as a second check.
3. Measure the world-model score (section 2a) on the helped links, to test whether the parent's neurons carry the quantity the child needs.
4. Repeat with a learner that can stack neurons on old ones (finding B2's missing piece), since the links that did not help are those needing a new neuron.

## 12. The command that would most quickly show me wrong (about 1 minute, other random starts, writes only files named `rows_verify_a.jsonl` and `verify_a_*`)

```
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/stepping && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 2 ../../../.venv/bin/python -W ignore run.py rows_verify_a.jsonl 12260-12269 three_steps,max4,or4,n_equal && ../../../.venv/bin/python -W ignore analyse.py rows_verify_a.jsonl verify_a | tail -5 ; rm -f rows_verify_a.jsonl verify_a_*
```

I am shown wrong if the ratio B/A of `max3`->`max4`, `or3`->`or4` or `two_steps`->`three_steps` is not below 0.85 in `verify_a_table.md`, or if the unrelated first task's ratio C/A is not above that of B on those links. (Use a new file name for a second try; the same name resumes.) The analysis step may stop early because that subset has few links; the table file is written before it does.

## 13. Files

All in `growing_networks/work/stepping/`: `st.py` (learner), `links.py` (links, chains, unrelated-task rule), `run.py` (runner, resumable), `analyse.py`, `repci.py`, `register.py`, `calib.py`, `rows_main.jsonl` and `rows_rep.jsonl` (every run, one line each), `main_table.md`, `main_summary.txt`, `rep_table.md`, `rep_ci.md`, `main_results.json`, `rep_results.json`, `cal_all.json` and `pilot_timing.jsonl` (tuning seeds 12290 to 12299). Notes: `swarm/agents/stepping/notes.md`.

## 14. The command run once on starts 12260 to 12269 (20261216)

It did not show me wrong: ratio B/A on those 10 new starts was 0.57 (`n_compare`->`n_equal`), 0.25 (`or3`->`or4`), 0.56 (`max3`->`max4`), 0.66 (`two_steps`->`three_steps`), and 0.71 (`P1`->`three_steps`); the unrelated first task had C/A of 0.79, 0.50, 1.07, 1.36 and 1.07.
