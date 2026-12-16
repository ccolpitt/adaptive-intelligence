# 20261216 Handoff: `exposures`, round twelve

Written on 16 December 2026 (machine clock, between 00:13 and about 01:35 UTC), logical core 0 only. Nothing of mine is running. No weight files exist anywhere; nothing was committed. Code, raw results and logs: `growing_networks/work/exposures/` (results in `results/`). Notes: `swarm/agents/exposures/notes.md`.

## 1. The plain answer

On the 30 chosen tasks of the task bank, a learner that takes curvature-aware steps (Levenberg-Marquardt, explained below) on a squared hinge loss needs a median of 3 showings of each question on the 12 easy tasks, 24 on the 12 middle tasks and 33 on the 6 hard tasks (10 random starts, seeds 12020 to 12029), against 20, 417 and 1,683 for today's learner (Adam, rate 0.03, cross-entropy loss), with the same network size, and it learned all 30 tasks where today's learner learned 27. So every one of the 30 tasks, including the bracket and calculator tasks, is at "tens" of showings of each question or below, the owner's aim; what lowers the number is the method that takes the step, then showing only the questions still wrong, and a larger step size; the size of the first weights, the way a number is shown and the cross-entropy-versus-hinge choice matter little or hurt.

Two cautions. First, all of this is about answering every **training** question right; it says nothing about rules carried to unseen questions, and for that the news is worse (section 6): for comparison, sum and count tasks, every question (shown or not) was right only when 70 to 90 percent of the questions had been shown, or never. Second, "best found" figures below choose the best of eight settings on the same starts, so they are somewhat optimistic; the Levenberg-Marquardt figures were fixed in advance and were checked again on other starts (section 9).

## 2. How an exposure is counted

An **exposure** is one showing of one question, with its right answer, to the learner's update rule. Two ways to report it, as the brief asks:

- **Showings of each question** = total exposures divided by the number of questions in the task (for a method that shows every question each time, this is the number of passes). For a method that shows only some questions, it is a mean over questions and can be below 1 (for example 0.8 means 6 of the 8 questions were shown once). Numbers in tables are medians over random starts; a start that did not learn within 3,000 showings (or 20 seconds) counts as "not learned" and a task counts as learned only if most starts learned it.
- **Different questions shown** = how many of the task's questions were shown at all (section 6).

Every pass that computes a loss, a gradient or a Jacobian over a set of questions counts one exposure per question in it, including the trial steps of a line search or a damping test (so the second-order method pays for every trial). The evaluator's own check "is every question right?" is not counted. The one exception is the arm "show only questions still wrong": choosing the wrong ones reads every answer each step, so that arm also reports exposures including those selection checks. A start that is right before any showing (by luck: for example the task "copy" with a positive random connection) is counted as one showing of each question; this happened on 90 of 2,700 runs in ex02 and 170 of 5,400 in ex03. **Compute** is an estimate of multiplications plus additions: 2 times the weights per question for a forward pass, 6 times for a gradient pass, and for the Jacobian method the Jacobian, the normal equations and a linear solve (formulas in `lib.py`). The estimate is rough; treat compute ratios as good to within a factor of about two.

Words: **Levenberg-Marquardt** is a method for squared-residual losses: each step solves a small linear system built from the slope and curvature of the residuals, with a damping term that is raised when the step makes things worse. **Squared hinge loss** is the square of how far an answer node falls short of the right sign at margin 1 (zero once it is on the right side by at least 1). **Hidden neuron**: a tanh unit between inputs and answers. **Held-back accuracy**: share of questions kept out of training that are answered right (section 2a of `wiki/Formal definitions.md`). **Commonest-answer share**: the held-back accuracy of always giving the commonest training answer. **Start**: one random starting network (seed).

## 3. The 30 tasks: today, and the best found

Hidden-neuron count per task is the smallest found by the bank's measure (`measure_results.json`) and is the same for all arms except where "x2" says it was doubled. "Today (bank record)" is the median number of steps recorded in `measure_results.json` (one step = one showing of each question; it was checked every 10 steps, so it is coarse). "My rerun" is the bank's own measure rerun on seeds 12000 to 12004 (ex01). "Adam control" is the same learner as the bank's, in 64-bit numbers and checked after every step, on 10 fresh starts (12020 to 12029, ex03); "none" means fewer than 6 of 10 starts learned it. "Best found" is the lowest median among eight settings tried in ex03 (the ELM arm excluded, section 5); in brackets, the setting and the hidden neurons it used. Total exposures at the best = showings times questions. The last three columns repeat the pre-chosen single setting: Levenberg-Marquardt with hinge loss, with the same network.

| Task | Group | Questions | Hidden neurons | Showings today (bank record) | Showings, my rerun, 5 starts | Showings, Adam control, 10 starts | Best median showings found (setting, hidden neurons) | Total exposures at the best | Levenberg-Marquardt + hinge: showings | Levenberg-Marquardt + hinge: total exposures | Levenberg-Marquardt + hinge: starts that learned it (of 10) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| copy | easy | 2 | 0 | 10 | 10 | 2.0 | 1.0 (wrong only, rate 0.1, 0) | 2 | 2.0 | 4 | 10 |
| not | easy | 2 | 0 | 10 | 10 | 1.0 | 1.0 (wrong only, hinge, 0) | 2 | 1.0 | 2 | 10 |
| and | easy | 4 | 0 | 20 | 20 | 9.0 | 1.0 (wrong only, rate 0.3, 0) | 4 | 2.0 | 8 | 10 |
| or | easy | 4 | 0 | 20 | 20 | 9.0 | 1.0 (wrong only, rate 0.3, 0) | 4 | 2.0 | 8 | 10 |
| same | easy | 4 | 1 | 20 | 30 | 20 | 7.0 (LM+hinge, x2 hidden, 2) | 28 | 8.0 | 32 | 10 |
| different | easy | 4 | 1 | 20 | 30 | 20 | 7.0 (LM+hinge, x2 hidden, 2) | 28 | 8.0 | 32 | 10 |
| and3 | easy | 8 | 0 | 30 | 30 | 27 | 0.8 (wrong only, rate 0.3, 0) | 6 | 4.0 | 32 | 10 |
| or3 | easy | 8 | 0 | 30 | 30 | 27 | 0.8 (wrong only, rate 0.3, 0) | 6 | 4.0 | 32 | 10 |
| and4 | easy | 16 | 0 | 30 | 30 | 26 | 0.9 (wrong only, rate 0.3, 0) | 14 | 4.0 | 64 | 10 |
| majority3 | easy | 8 | 0 | 30 | 20 | 13 | 1.0 (wrong only, rate 0.3, 0) | 8 | 2.0 | 16 | 10 |
| same_ab | easy | 8 | 1 | 30 | 40 | 30 | 6.0 (LM+hinge, x2 hidden, 2) | 48 | 8.5 | 68 | 10 |
| plus_four | easy | 4 | 0 | 30 | 20 | 18 | 2.0 (LM+hinge, 0) | 8 | 2.0 | 8 | 10 |
| mul_check | middle | 160 | 4 | 290 | 395 | 532 | 11 (wrong only, rate 0.1, 4) | 1,818 | 34 | 5,360 | 10 |
| will_leave | middle | 112 | 1 | 300 | 240 | 327 | 6.6 (wrong only, rate 0.3, 1) | 744 | 22 | 2,464 | 10 |
| equal3 | middle | 64 | 3 | 320 | 550 | 433 | 6.5 (wrong only, rate 0.3, 3) | 414 | 21 | 1,344 | 10 |
| count3 | middle | 8 | 1 | 330 | 90 | 296 | 12 (LM+hinge, x2 hidden, 2) | 96 | 14 | 116 | 10 |
| n_add_check | middle | 112 | 4 | 330 | 210 | none | 16 (wrong only, rate 0.3, 4) | 1,766 | 36 | 4,088 | 10 |
| mirror_lr | middle | 512 | 4 | 335 | 190 | 300 | 7.6 (wrong only, rate 0.3, 4) | 3,892 | 23 | 11,776 | 10 |
| sub_check | middle | 112 | 3 | 355 | 180 | 472 | 12 (wrong only, rate 0.3, 3) | 1,400 | 44 | 4,928 | 8 |
| echo | middle | 256 | 6 | 360 | 310 | 338 | 4.6 (wrong only, rate 0.3, 6) | 1,186 | 24 | 6,144 | 10 |
| count5 | middle | 32 | 4 | 370 | 380 | 593 | 16 (LM+hinge, x2 hidden, 8) | 512 | 26 | 816 | 10 |
| n_max | middle | 64 | 0 | 380 | 450 | 402 | 6.0 (LM+hinge, small first weights, 0) | 384 | 7.0 | 448 | 10 |
| mul3 | middle | 64 | 6 | 385 | 480 | 464 | 16 (LM+hinge, x2 hidden, 12) | 1,024 | 22 | 1,376 | 10 |
| abs_diff | middle | 16 | 3 | 400 | 350 | 130 | 14 (LM+hinge, x2 hidden, 6) | 216 | 24 | 392 | 10 |
| n_add | hard | 16 | 2 | 620 | 1230 | 900 | 24 (LM+hinge, x2 hidden, 4) | 384 | 30 | 488 | 10 |
| add3 | hard | 64 | 6 | 960 | 1525 | none | 24 (LM+hinge, x2 hidden, 12) | 1,568 | 35 | 2,240 | 10 |
| c_all_ops | hard | 48 | 6 | 1070 | 465 | 882 | 20 (LM+hinge, x2 hidden, 12) | 984 | 32 | 1,512 | 10 |
| B1 | hard | 27 | 3 | 505 | 880 | none | 19 (LM+hinge, x2 hidden, 6) | 513 | 30 | 824 | 10 |
| B2 | hard | 243 | 16 | 1450 | 2275 | 1290 | 28 (LM+hinge, x2 hidden, 32) | 6,804 | 53 | 12,879 | 10 |
| add4 | hard | 256 | 12 | 1650 | 1795 | 2076 | 34 (LM+hinge, x2 hidden, 24) | 8,576 | 49 | 12,544 | 10 |

Who is at tens: all 12 easy tasks (8 showings or fewer with Levenberg-Marquardt; 1 or fewer with "wrong only" on the tasks whose answer is a single yes/no). The 12 middle tasks are at 7 to 44 showings (Levenberg-Marquardt) and 4.6 to 16 at best. The 6 hard tasks are at 30 to 53 (Levenberg-Marquardt, same network) and 19 to 34 at best, but the best used a doubled hidden layer. Nothing is above 53 on any task. What still stands in the way is not the number of showings but what the showings teach (section 6), and compute: Levenberg-Marquardt solves a linear system per step, so on the hard tasks it saves exposures (about 50 times fewer) but only about 2.5 times in compute (median 4.9e8 against 1.2e9 multiplications and additions on the hard tasks; 1.4e7 against 1.8e7 on the middle tasks; 7e2 against 3.4e3 on the easy ones; my estimate, see section 2).

## 4. What lowers showings, one change at a time (ex02)

Each row changes one thing from the control (today's learner). 30 tasks, 5 starts each (seeds 12010 to 12014); "median ratio" is the median over tasks of (median showings with the change) / (median showings of control), so below 1 is fewer showings, and a task the change failed to learn counts as infinity. Median showings by group, and tasks learned (at least 3 of 5 starts) out of 30 (control: 28).

| Change from control | Median showings, easy tasks | Middle tasks | Hard tasks | Tasks learned of 30 | Median ratio to control |
|---|---|---|---|---|---|
| none (control, Adam rate 0.03, cross-entropy) | 20 | 444 | 1,162 | 28 | 1 |
| Adam rate 0.01 | 41 | 1,090 | none | 25 | 2.7 |
| Adam rate 0.1 | 9.0 | 165 | 1,176 | 28 | 0.41 |
| Adam rate 0.3 | 4.0 | 60 | none | 25 | 0.23 |
| Adam rate 1.0 | 2.0 | 66 | none | 20 | 0.30 |
| plain gradient steps with a search along the step | 14 | 224 | none | 24 | 0.95 |
| L-BFGS (a method that builds a curvature estimate from past steps) | 4.0 | 44 | none | 23 | 0.27 |
| Levenberg-Marquardt, squared-error loss | 4.0 | none | none | 13 | not learned on most tasks |
| **Levenberg-Marquardt, squared hinge loss** | **3.0** | **27** | **40** | **30** | **0.079** |
| Adam, squared-error loss | 16 | none | none | 16 | 1.1 |
| Adam, squared hinge loss | 16 | 198 | 470 | 30 | 0.67 |
| first weights 0.2 times as large | 10 | 364 | 1,192 | 25 | 0.94 |
| first weights 2 times as large | 22 | 547 | 1,498 | 27 | 1.4 |
| first weights lined up with the error (finding O2), with the solver bug, see below | 25 | 305 | 1,210 | 29 | 1.0 |
| each number as one value in [-1, 1] | 20 | none | none | 17 | 2.3 |
| each number as one input per value | 19 | 352 | 810 | 27 | 1.0 (identical to ordered code on yes/no inputs) |
| show only questions still answered wrong (Adam 0.03) | 4.6 | 38 | 169 | 30 | 0.20 |
| hidden layer doubled | 12 | 150 | 234 | 30 | 0.60 |

Findings from this table, in order of size:

1. The method matters most. Levenberg-Marquardt on the hinge loss cut the median showings to 0.079 of control (verdict of the registered prediction: supported on this part), learned every task, and with the squared-error loss it did not: the squared-error loss pulls answers toward exactly +1 and -1, and on tasks with several answer nodes this kept fighting questions that were already right.
2. Showing only the still-wrong questions cut it to 0.20 of control, with no larger network. But the choice reads every answer each step; counting that, the exposures were 0.71 of control, not 0.2. (The prediction "more than control once checks are counted" was refuted.)
3. A larger step helps until it breaks learning: Adam rate 0.3 halves showings but fails on the hard tasks (25 of 30 learned).
4. Doubling the hidden layer cuts showings to 0.60 of control, which is the "buy fewer exposures with a larger network" case; the brief asks for it to be said. It is used only in the "best found" column where marked.
5. Lining up the first weights with the error (finding O2) did not lower showings: the 40 candidate-training steps per neuron are exposures too. In ex02 it used a least-squares solver that I later found returns wrong answers when its matrix loses rank, so the ex02 row is not reliable. In ex03b, with the solver fixed and Levenberg-Marquardt, the lined-up start needed 4.9 times more median showings than the same method with the ordinary random start (supported as predicted). It may still shorten the later growth of a network (what O2 was about); I did not test that.
6. Number coding: one value per number was clearly worse (17 of 30 tasks learned); one input per value gives the same as the ordered code on yes/no inputs and is slightly better on the hard tasks (810 against 1,162 median showings).

## 5. A large random network (ex03b, ex03c)

A hidden layer as wide as the number of questions (at most 600), random weights and random biases, and one least-squares step for the answer layer, fits every training question of all 30 tasks on 10 of 10 starts with one showing of each question (ex03c, registered prediction supported: 30 of 30 tasks). It needs as many hidden neurons as there are questions, 2 to 512 (243 for B2 and 256 for add4, against 16 and 12 in the control). With zero biases (ex03b) it learned only 17 of 30 tasks, because zero biases make every hidden feature an odd function of the input and the "same" and parity-type tasks need an even one. I did not measure its held-back accuracy: a layer this wide can store the answers as a table, so read it as a lookup table, not as a learner that found the rule. It marks the floor of one showing, bought with network size, and is not used in any "best found" figure.

## 6. Different questions shown (ex04, ex05)

Hypothesis (registered): comparison tasks have a short rule, so a third of the questions should be enough. It was refuted. For each task, a random share of the questions was shown (10 percent to 90 percent), the network was trained until every shown question was right, and the rest were tested. Starts: 10 each, seeds 12030 to 12039. Cells: held-back accuracy (share of held-back questions answered right), median over starts; in brackets, starts of 10 that got every question of the task right, shown or not. "Commonest" is the commonest-answer share. Full table with both learners: `results/an04.txt`; here Adam (rate 0.03) except where marked.

| Task | Questions | Commonest | 10% shown | 30% shown | 50% shown | 70% shown | 90% shown | Smallest share shown with every question right on 8 of 10 starts |
|---|---|---|---|---|---|---|---|---|
| n_less (is a < b) | 64 | 0.53 | 0.74 (0) | 0.88 (0) | 0.95 (0) | 0.92 (2) | 1.00 (8) | 0.9 |
| lit_less | 64 | 0.66 | 0.74 (0) | 0.90 (1) | 0.94 (1) | 0.95 (4) | 1.00 (10) | 0.9 (0.7 with Levenberg-Marquardt) |
| half6 | 64 | 0.66 | 0.75 (0) | 0.88 (0) | 0.97 (4) | 0.95 (4) | 1.00 (9) | 0.9 (0.7 with Levenberg-Marquardt) |
| majority5 | 32 | 0.45 | 0.64 (0) | 0.80 (1) | 0.84 (0) | 0.95 (5) | 1.00 (10) | 0.9 (0.9 with Levenberg-Marquardt) |
| n_equal | 64 | 0.87 | 0.74 (0) | 0.79 (0) | 0.77 (0) | 0.74 (0) | 0.67 (0) | none |
| n_compare | 64 | 0.40 | 0.52 (0) | 0.68 (0) | 0.69 (0) | 0.68 (0) | 0.75 (1) | none |
| n_add_check | 112 | 0.86 | 0.66 (0) | 0.73 (0) | 0.73 (0) | 0.71 (0) | 0.77 (1) | none |
| n_add (sums) | 16 | 0.09 | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.00 (0) | none |
| add3 (sums) | 64 | 0.12 | 0.04 (0) | 0.06 (0) | 0.06 (0) | 0.16 (0) | 0.33 (0) | none |
| count5 | 32 | 0.27 | 0.03 (0) | 0.07 (0) | 0.16 (0) | 0.40 (0) | 0.50 (0) | none |
| parity6 | 64 | 0.47 | 0.43 (0) | 0.40 (0) | 0.39 (0) | 0.58 (0) | 0.67 (0) | none |

What this means: showing only a few questions gives a good guess on the comparison tasks (0.88 to 0.95 held-back accuracy with 30 to 50 percent shown, against 0.53 to 0.66 for the commonest answer), but "every question right" needs 70 to 90 percent of them shown. n_equal, n_compare and n_add_check stay at or below the commonest-answer share at every share shown: the network memorised the shown questions (by the definition of section 2a of `wiki/Formal definitions.md`, "memorised"). Sums, counts and parity are answered no better than guessing until most questions are shown, which agrees with finding P6 that sums reach about 0.7 only with several hidden neurons and one third held back. A small pull of every weight toward zero (weight decay 0.001, 0.01, 0.1 per question, Levenberg-Marquardt, ex05, seeds 12040 to 12049) did not lower the share: the same 0.7 on lit_less, half6 and majority5, never on n_less; decay 0.1 raised held-back accuracy on n_equal (0.92 at 90 percent shown, against 0.67) and n_add_check (0.91, against 0.68) but still left questions wrong. Prediction of ex05 refuted. So fewer showings of each question does not yet mean fewer different questions: the second is the real floor.

## 7. The rule of no outside hands (section 0 of `wiki/Formal definitions.md`)

These are tiny fixed-size networks trained offline on a task given as a complete list of questions; the program sets the task, the sizes (taken from the bank's measure), the learner and the stopping test. So the training process is "outside hands" in the same sense as every earlier measure of the bank (the program decides what to show, when to stop, which network size to use, and in the "wrong only" arm which questions to show); nothing switches neurons by task name, no outputs are chosen by task name, and no network answers anything here. I did not run the ten questions as a checklist on a network that answers; this work measures learning only.

## 8. The rule that tasks must be true (section 0a)

All tasks used (the 30 and the 11 of section 6) come from `bank.py`, whose answers are checked two ways by `check_bank.py` ("ALL CHECKS PASSED", taskbank agent). I used them as given. No made-up-answer control was used. I did not re-verify any task's answers beyond the bank's own check.

## 9. How sure I am

- Solid: Levenberg-Marquardt with hinge loss needs far fewer showings than today's learner on the 30 tasks. The registered ex03 prediction was supported on all four parts (median 3 easy, 23.5 middle; ratio 0.128 to control; wrong-only at rate 0.3, 0.181). It held again on three other starts (12090 to 12092): control medians 12, 344, 961, Levenberg-Marquardt 3, 22.5, 42.5, all 30 tasks learned by both on at least 2 of 3 starts.
- Medium: the "best found" column (best of eight settings on the same 10 starts, so optimistic; for tasks with 4 to 16 questions a median showing of 1 to 8 rests on very few discrete values).
- Medium: compute ratios (my cost formulas are estimates).
- Weak: 5 starts in ex02 and ex01; for the hard tasks starts differ by a factor of two to three (n_add: my rerun 1,230 against the record's 620).
- Not measured: durability, forward help, held-back accuracy of the fast learners (only for ex04/ex05, where Levenberg-Marquardt generalised no better than Adam), world-model score. Whether few showings produce shallow learning is open: the learners that reach tens of showings did so on training questions only.

## 10. Experiments, with verdicts (all registered before they ran, in `growing_networks/records/experiments.jsonl`)

| Id | What | Verdict, worked out by hand where the recorded one differs |
|---|---|---|
| ex01-reproduce-measure | The bank's measure rerun on seeds 12000 to 12004 | Recorded "inconclusive": the median ratio of new to recorded steps was 1.0 (parts 1 and 2 supported), but the third part, "at most 6 of 30 tasks off by more than a factor of 1.5", was a single number the judge would not score; the number was 12, so that part is refuted. Hard-task medians vary a lot by start. |
| ex02-levers-one-at-a-time | 17 single changes, 30 tasks, 5 starts | Refuted overall: 5 of 6 parts supported; the part "wrong-only exposures counting selection checks exceed control" was refuted (0.71 of control). Zero-showing luck starts were corrected afterwards (one showing counted); the table above uses the corrected data and the conclusions did not change. |
| ex03-combined-levers | Combined, fresh starts 12020 to 12029 | Supported on all 4 parts. |
| ex03b-lined-and-large-fixed | Rerun of two arms after a solver bug | Recorded "inconclusive" (single-number part); by hand: part 1 supported (lined-up start 4.9 times more showings), part 2 refuted (zero-bias large network learned 17 of 30, not 28). |
| ex03c-large-random-network | Random biases | Recorded "inconclusive" (single number); by hand: supported (30 of 30). |
| ex04-different-questions-shown | Share of questions shown | Refuted (n_less needs 0.9, not 0.5 or less). |
| ex05-weight-decay-fewer-questions | Weight decay | Refuted. |

Disclosures: a pilot on 4 tasks, one start (seed 12999, outside my range) was used to debug the code before registering ex02. ex03's arms were picked after ex02 (so the levers were tuned on other starts than ex03's). ex03b and ex03c were added after finding a bug (least-squares solver default) and a flaw (zero biases) while reading ex03. ex05 was thought up after seeing ex04.

## 11. Proposal for `wiki/Formal definitions.md` (how every experiment should count and report exposures)

**Counting exposures.** An exposure is one showing of one question, with its right answer, to the learner's update rule: every pass that computes a loss, a gradient or any other quantity from a question's answer counts one exposure per question in it, including trial steps of a line search or damping test and any passes used to choose which questions to show; the evaluator's own check that every question is right is not counted, and a start that is right before any showing counts as one showing. Report always two numbers: **showings of each question** (exposures divided by the number of questions; a median over at least 5 random starts, with starts that did not learn counted as not learned) and **total exposures** (the same without dividing); for a learner that shows only part of a task, also **different questions shown** (how many of the task's questions were shown at all) and **held-back accuracy**; and report the hidden neurons, the network's weights, the compute and the learner (method, loss, step size) beside them, so that exposures bought with a bigger network or a costlier step can be seen. Tasks learned in a sequence report exposures per task and in all (section 2a).

## 12. The command that would show me wrong

About 75 seconds on core 0, writes to a temporary file it deletes, accepts other starts:

`OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python growing_networks/work/exposures/check_other_seeds.py 12093 12094 12095`

It runs today's learner and Levenberg-Marquardt with hinge loss on all 30 tasks and prints median showings per group. I would be wrong if the second no longer lies far below the first (median medians of about 3, 23 and 40 against 12, 340 and 960 at seeds 12090 to 12092).

## 13. What I would do next

1. Test whether the fast learners keep the rule: held-back accuracy and durability of networks taught with Levenberg-Marquardt against Adam, since few showings may mean shallow learning (owner's point 3).
2. Ask what makes unseen questions right on n_equal, n_compare and sums (more hidden neurons, a different coding of numbers, or teaching a simpler task first) and measure it as different questions shown; this is where `stepping` and `qualities` come in.
3. Make Levenberg-Marquardt a part of the grown network's loop (it needs the Jacobian, so it costs more in compute on larger networks).
