# 20261216 Handoff: `qualities`, round twelve

Written about 02:05 UTC on 16 December 2026. Agent `qualities`, logical core 3 only, random starts (seeds) 12300 to 12399 (used: 12300 to 12309, 12350 to 12369, 12370 to 12379). Nothing of mine is running. Code, raw results and tables are in `growing_networks/work/qualities/` (no weight files anywhere; the trained networks lived in memory only). Seven experiments are registered and reported: `q01` to `q07`.

## 1. The plain answer

**Yes, the six qualities and the world-model score can be measured, and the kit passes 169 of 170 known-answer checks. No, in these experiments a higher world-model score did not go with more forward help or with more durable learning.** On 1,200 runs (four task sets, 9 to 11 ways of teaching, 30 random starts each), the rank correlation (Spearman; 0 means no link, 1 means the two always rise together) between the world-model score and breadth (the mean forward help over four new tasks) was -0.07, 0.02, 0.14 and -0.07 inside the four task sets, and -0.29 over all runs pooled (interval -0.34 to -0.24), the pooled value being negative because the networks grown from one neuron have the highest breadth and a low world-model score. Teaching a network the true inner quantity on purpose raised its world-model excess three to four times (to 0.72 and 0.54 on arithmetic and counting, from 0.16 and 0.18) and did not raise its breadth or its durability.

### Words used in this document

- **Task set**: a chain of tasks from the task bank with a true quantity behind them. `arith`: n_add, add3, then the target add4 (a+b+c+d). `count`: count3, count4, then the target count6. `grid`: lit-cell counts of two strips of three cells, then the target lit_less (does the left strip have fewer lit cells). `bracket`: B1 (a op b), then the target B2 ((a op b) op c). The **true quantity** is what is not the answer but is true of the world of the question: a+b+c; the number of switches on among the first four; the number of lit cells in each strip; the value of the bracket. Every answer in every task is true (section 8).
- **Four new tasks** per set, taught after the target to measure forward help: two of the same skill and two of another skill (listed in `register.py`).
- **Way of teaching** (the arms): `fixed_alone` (a large fixed network of 32 hidden neurons, numbers in the ordered code of findings L3 and N5, the target alone, the plain control); `grown_alone` (grown from one neuron, adding one when the loss has not fallen 1% in 60 steps, with weight decay 0.003); `fixedwd_alone` (32 neurons with weight decay 0.01); `small_alone` (8 neurons); `scalar_alone` (a number shown as one value on one input); `onehot_alone` (one input for each value); `related_first` (the simpler related tasks first, one after another, then the target); `together` (related tasks and target in one training); `aux_true` (**my own way**: the target alone, with a second output asked for the true inner quantity while learning); `grown_related`; and `control_shuffled_related` (**a control, in a network thrown away after the comparison**: related tasks first with shuffled, therefore false, answers, then the true target).
- **Exposure**: one showing of one question with its right answer. One training step shows every training question once, so the **exposures to learn** a task is the number of steps until every training question is right. A third of each task's questions is held back from training.
- **Breadth, forward help (H), durability (D), relearning saving (R), head start (Z), held-back accuracy (G), world-model score (M)**: exactly as in section 2a of `wiki/Formal definitions.md`; how I measured each is in section 3. **World-model excess (Mx)** is M minus the same reader's score on a network never taught anything (section 2).

## 2. Changes I propose to the definitions (section 2a)

Each is a change the measurements forced.

1. **World-model score.** Replace "how well the quantity can be read from the hidden neurons, from 0 to 1" by: *the accuracy of a one-layer reader (linear, trained on four fifths of the questions and scored on the other fifth, five-fold) minus the accuracy of the same reader on a network of the same design with the same number of live neurons that was taught nothing.* Reason: an untaught network of 32 random tanh neurons already gives the one-layer reader about 0.17 on a+b+c and 0.57 on the bracket value (the large taught network: 0.34 and 0.58), so the raw score mostly measures the inputs. **The reader must stay one layer**: experiment q07 showed that a reader with one hidden layer reads the quantity better from the untaught network (0.81 on a+b+c) than from the taught large network (0.72), so with it the excess over the untaught network is lower, not higher (median change -0.21), and the score would measure the reader.
2. **Forward help.** The ratio 1 - E_after / E_scratch has no lower bound and is unstable when the exposures from nothing are few: the mean for `small_alone` on arithmetic was -5.3 because one new task needed 7 times more exposures after the target than from nothing. Replace "the mean of H" by: *the mean of H with each H floored at -1, and the share of new tasks with H above 0*; never report H for a new task that needs under 20 exposures from nothing. (Flooring did not change any correlation in this report by more than 0.03.)
3. **Forward help needs a control.** In q05 a grown network taught shuffled (false) related answers first had as much breadth (median 0.59) as one taught the true related tasks (0.43). Add: *report H(B | A taught true) beside H(B | A taught with shuffled answers); the difference is the help that comes from the content of A.* The baseline "from nothing" also pays for waiting to grow (a grown network that already has neurons need not wait), so for networks that grow, the baseline must be given the same number of neurons at the start, or the control above used.
4. **Durability** needs a floor: after two later tasks, D on arithmetic and counting fell to 0.01 to 0.16, which is the commonest-answer share (0.15 to 0.27) and not "partly kept". Report D minus the commonest-answer share, and say which later tasks and how many steps.
5. **Exposures when tasks are taught together.** For a task taught in a mixed batch only the batch has an exposure count. Define E(T) in that case as the steps until the whole batch is right, and say so.
6. **Held-back accuracy** from a task with fewer than 20 held-back questions is too noisy to use: count3 has 3, n_add 5. Require at least 20.

## 3. How each quality was measured here (what was designed)

All in `growing_networks/work/qualities/ql.py` (the kit) and `cell.py` (one task set, one way, one random start). A **cell** is one task set under one way of teaching.

- **Network.** One hidden layer of tanh neurons, one group of answer neurons (one per possible value, the highest wins), Adam full batch, cross-entropy. A question is shown as the coded numbers plus an **instruction** that describes the task (which of the slots it reads, which operations it does: add, subtract, count, parity, yes or no, and so on). The same answer neurons serve every task of a set. A grown network starts with one live neuron out of 24 slots.
- **Held-back accuracy G**: share of the held-back third answered right; compared with the commonest-answer share. Memorised: every training question right and G at most 0.1 above that share.
- **Durability D**: after the target is learned, the two other-skill new tasks are taught, one after the other, with no practice of the target; D is the share of the target's training questions still right.
- **Relearning saving R**: then the target is taught again; R = 1 - (exposures again) / (exposures the first time).
- **Forward help H** for each of four new tasks: exposures to learn it after the target (and after the related tasks), against exposures to learn it from nothing in a network of the same design and the same random start. **Head start Z**: share of the new task's questions right before it is shown, minus the same for the untaught network. **Breadth**: the mean of H over the four.
- **World-model score**: a ridge-regression reader (one layer) from the hidden neurons to the quantity's value, five-fold cross-validated, minus the same on the untaught network with the same number of live neurons.
- **Early signals**, read while the target is learned: world-model excess when half the training questions are right and when all are; held-back accuracy; exposures to learn the target; the participation ratio (how many directions the hidden activity uses); the size of the first-layer weights.
- **Checks of the kit (q01).** Known-answer cases: a network taught nothing has head start 0 and excess 0 exactly; forward help with nothing taught first is exactly 0; durability is 1 when nothing is taught after and below 1 after later tasks; a network taught shuffled answers learns every training question and answers held-back questions no better than the commonest answer plus 0.1; a hand-made hidden layer that holds the quantity is read above 0.99 and noise is read near the commonest share; and the answers of all tasks I used were recomputed from their rules. **169 of 170 passed** (17 checks on each of 10 random starts). The one failure (a read of 0.984, against my threshold of 0.99, on seed 12301) comes from the two rarest values, 4 questions of 256 each; the registered prediction was therefore refuted by a margin of 0.006.

## 4. The table of cells

Mean over 30 random starts (12300 to 12309 in q02, 12350 to 12369 in q04), 1,200 runs. Source: `growing_networks/work/qualities/tables_q02q04.md` (more columns; the same by task set for q02 and q04 alone are in `tables_q02.md`, `tables_q04.md`). A dash means the way does not apply (the number codings differ only where there are numbers).

Exposures to learn the target (steps; every training question shown once per step; lower is better; the aim of the project owner is tens for an easy task, and only `grid` is near it):

| Way of teaching | arith | count | grid | bracket |
|---|---|---|---|---|
| fixed_alone (plain control) | 550 | 215 | 54 | 498 |
| grown_alone | 2,485 | 1,650 | 139 | 1,660 |
| fixedwd_alone | 852 | 283 | 54 | 962 |
| small_alone (8 neurons; did not learn in 6,000 steps on arith and bracket) | 6,000 | 1,647 | 129 | 5,928 |
| scalar_alone | 1,294 | - | - | 916 |
| onehot_alone | 573 | - | - | 531 |
| related_first (target phase only; the related tasks cost about 200 more exposures on arith and 125 more on bracket) | 621 | 186 | 57 | 445 |
| together (the whole batch) | 565 | 234 | 190 | 526 |
| aux_true | 744 | 245 | 65 | 627 |
| grown_related | 1,997 | 1,730 | 106 | 1,904 |
| control_shuffled_related | 486 | 208 | 56 | 510 |

Held-back accuracy G (share of held-back questions right; the commonest-answer share is 0.15, 0.27, 0.65, 0.32; higher is better):

| Way of teaching | arith | count | grid | bracket |
|---|---|---|---|---|
| fixed_alone | 0.72 | 0.52 | 0.88 | 0.44 |
| grown_alone | 0.92 | 0.90 | 0.91 | 0.63 |
| small_alone | 0.94 | 0.86 | 0.88 | 0.48 |
| scalar_alone | 0.95 | - | - | 0.40 |
| onehot_alone | 0.59 | - | - | 0.45 |
| related_first | 0.68 | 0.53 | 0.88 | 0.45 |
| aux_true | 0.74 | 0.54 | 0.88 | 0.46 |
| control_shuffled_related | 0.53 | 0.52 | 0.87 | 0.44 |

On bracket, the share of runs that only **memorised** the target (all training questions right, held-back no more than 0.1 above the commonest answer) was 0.40 for fixed_alone, 0.67 for scalar_alone, 0.43 for onehot_alone, 0.33 for related_first and 0.00 for grown_alone; on arith it was 0.00 for every way.

World-model excess Mx (score minus the untaught network's score; 0 means no more than an untaught network; higher is better), breadth (mean forward help over four new tasks, each floored at -1 in the correlations, not in this table; 0 means no help, below 0 means the new tasks needed more exposures than from nothing), durability D (share of the target still right after two later tasks), and relearning saving R:

| Way of teaching | Mx arith / count / grid / bracket | breadth arith / count / grid / bracket | D arith / count / grid / bracket | R arith / count / grid / bracket |
|---|---|---|---|---|
| fixed_alone | 0.16 / 0.18 / 0.01 / 0.02 | -0.96 / -0.01 / 0.02 / 0.41 | 0.06 / 0.10 / 0.67 / 0.65 | 0.61 / 0.60 / 0.34 / 0.89 |
| grown_alone | 0.10 / 0.17 / 0.14 / 0.06 | 0.41 / 0.10 / -0.24 / 0.80 | 0.01 / 0.08 / 0.49 / 0.33 | 0.31 / 0.65 / 0.56 / 0.66 |
| fixedwd_alone | 0.10 / 0.20 / 0.01 / 0.06 | -0.89 / -0.14 / 0.02 / 0.53 | 0.01 / 0.08 / 0.59 / 0.48 | 0.22 / 0.35 / 0.30 / 0.75 |
| small_alone | 0.06 / 0.15 / 0.08 / 0.07 | -5.27 / -1.42 / 0.03 / -1.08 | 0.03 / 0.08 / 0.60 / 0.57 | 0.08 / -0.98 / 0.28 / 0.03 |
| scalar_alone | 0.14 / - / - / 0.07 | -0.93 / - / - / 0.51 | 0.05 / - / - / 0.52 | 0.63 / - / - / 0.84 |
| onehot_alone | 0.19 / - / - / 0.08 | -0.57 / - / - / 0.47 | 0.03 / - / - / 0.67 | 0.51 / - / - / 0.90 |
| related_first | 0.24 / 0.20 / 0.02 / 0.06 | -0.92 / 0.03 / 0.01 / 0.43 | 0.08 / 0.10 / 0.68 / 0.69 | 0.67 / 0.56 / 0.39 / 0.89 |
| together | 0.19 / 0.18 / 0.05 / 0.02 | -0.69 / 0.09 / -0.02 / 0.43 | 0.16 / 0.10 / 0.77 / 0.73 | 0.72 / 0.70 / 0.88 / 0.92 |
| aux_true (own way) | **0.72 / 0.54** / 0.08 / **0.35** | -1.10 / 0.03 / 0.04 / 0.42 | 0.12 / 0.09 / 0.68 / 0.63 | 0.63 / 0.63 / 0.49 / 0.91 |
| grown_related | 0.10 / 0.19 / 0.12 / 0.05 | 0.46 / 0.05 / -0.50 / 0.81 | 0.01 / 0.09 / 0.51 / 0.32 | 0.13 / 0.66 / 0.65 / 0.66 |
| control_shuffled_related (control) | 0.12 / 0.16 / 0.02 / 0.02 | -0.53 / 0.01 / 0.01 / 0.42 | 0.08 / 0.10 / 0.68 / 0.69 | 0.54 / 0.55 / 0.38 / 0.89 |

Cost (counted, not timed): learning compute (multiplications and additions to teach the target and its related tasks) of the grown network against the fixed network of the same teaching order, median ratio arith 0.25, count 0.35, grid 0.09, bracket 0.36 (and 0.30, 0.46, 0.09, 0.54 for related tasks first). The grown networks end with 1.2 to 7 live neurons against 32, so the answering compute ratio per question (grown against fixed) is about 0.12, 0.06, 0.03 and 0.22: below 1, which is good. The memory ratio is the same fractions. The expected cost to answer over task frequencies was not measured here (agent `frequency`).

**The two-arm test** (target taught after simpler related tasks, against alone; same network design; paired by random start; 30 starts per row; the median change in exposures to learn the target):

| Task set | Large fixed network: change after true related tasks (starts with fewer exposures) | Same, related tasks with shuffled answers (control) | Grown network: change after true related tasks |
|---|---|---|---|
| arith | +13% (10 of 30) | -5% (18 of 30) | -30% (24 of 30) |
| count | -14% (22 of 30) | -1% (15 of 30) | -12% (18 of 30) |
| grid | +9% (10 of 30) | +7% (10 of 30) | -32% (19 of 30) |
| bracket | -11% (21 of 30) | +4% (13 of 30) | +13% (5 of 30) |

So the related tasks reduced the exposures to learn the target for the large fixed network on counting (14% fewer) and brackets (11% fewer), where the shuffled-answer control did not, and for the grown network on arithmetic, counting and grids, but not on brackets. In no row did the preparation pay for itself: exposures in all (related tasks plus target) were always above the exposures of the target alone (for example arith 823 against 541, bracket 570 against 496). Durability and held-back accuracy of the target were not improved by the related tasks (tables in `tables_q02q04.md`).

## 5. The test of the owner's hypothesis

Registered as q02 (10 random starts), repeated as q04 (20 other starts) before q02 was read. Both gave the same verdict: five of six registered parts held, one failed (aux_true breadth was not "no higher" than the plain network's: 0.036 against -0.021, a gap of 0.06; the standard deviation of breadth between random starts of the plain network is 0.36, 0.14, 0.13 and 0.11 in the four sets).

Rank correlation of the world-model excess with each quality, on 1,200 runs and 40 cells (a cell is a task set under a way of teaching, 30 starts):

| Paired with world-model excess | arith | count | grid | bracket | all 1,200 runs pooled (interval from resampling) | across the 40 cell means |
|---|---|---|---|---|---|---|
| breadth | -0.07 | 0.02 | 0.14 | -0.07 | -0.29 (-0.34 to -0.24) | -0.33 |
| forward help, same skill | -0.09 | -0.03 | 0.08 | -0.06 | -0.24 | -0.25 |
| forward help, other skill | -0.03 | 0.08 | 0.15 | -0.06 | -0.28 | -0.46 |
| durability | 0.50 | -0.06 | -0.20 | -0.03 | -0.41 | -0.56 |
| relearning saving | 0.40 | 0.15 | 0.30 | 0.02 | 0.06 | 0.01 |
| head start | 0.14 | -0.02 | 0.16 | -0.16 | -0.38 | -0.54 |

What this shows. Inside a task set the link of the world-model excess with breadth is close to zero (largest 0.14), and inside one way (differences between random starts only) the mean link is -0.03 over 40 cells. The pooled link is negative because network size confounds it: the grown networks (1 to 7 neurons) have a low excess and the highest breadth (rank correlation of breadth with the number of live neurons: -0.36, 0.01, -0.32, -0.32). Restricting to the eight ways that all use 32 neurons does not remove it (pooled -0.37 on 840 runs; inside sets -0.10, 0.05, -0.03, -0.03). A modest link appears with relearning saving (0.40, 0.15, 0.30, 0.02 inside the sets) and with durability on arithmetic only (0.50), which rest mostly on the `aux_true` way, and the pooled link with relearning saving is 0.06. **The intervention shows it most plainly:** `aux_true` raised the excess to 0.72, 0.54 and 0.35 on arith, count and bracket (against 0.16, 0.18, 0.02) and breadth stayed at -1.10, 0.03 and 0.42 (against -0.96, -0.01, 0.41), durability at 0.12, 0.09, 0.63 (against 0.06, 0.10, 0.65).

**Why the hypothesis may still be true, and what I have not tested.** (a) My reader is one layer. A quantity held in the hidden neurons in a nonlinear form would be missed (but see section 2, item 1: a stronger reader reads the untaught network too). (b) All my networks have one hidden layer and answer on shared answer neurons; durability fell to the commonest-answer share on arith and count, which hides any benefit. (c) The new tasks share the answer neurons with the target; forward help may need a world model that is also reused through the answer. (d) Forward help of the grown networks is mostly capacity (next paragraph) and so swamps the content effect I wanted to see. These are untested; they are not evidence for the hypothesis. I report it whichever way it comes out: **in these 1,200 runs it did not.**

**Capacity, not content, explains the forward help of the grown networks (q05, supported).** A grown network taught shuffled (false) related answers first had median breadth 0.59, the same network taught the true related tasks had 0.43 (40 runs each, the same random starts). By task set (true / shuffled): arith 0.47 / 0.56, count -0.05 / 0.12, grid 0.34 / 0.21, bracket 0.81 / 0.79. So a grown network learns later tasks in fewer exposures mainly because it already holds neurons and does not wait to grow them, not because of what it learned.

## 6. The early signal

Registered q03 (on q02) and q06 (on q04, before it was read). Rank correlation of each signal, read when the target is learned and before any later task, with the later breadth, inside each task set (1,200 runs):

| Signal read while learning the target | arith | count | grid | bracket |
|---|---|---|---|---|
| minus the size of the first-layer weights (smaller is better) | **0.59** | 0.00 | 0.24 | **0.56** |
| world-model excess when the target is learned | -0.07 | 0.02 | 0.14 | -0.07 |
| world-model excess when half the training questions are right | 0.06 | 0.14 | -0.01 | 0.05 |
| held-back accuracy of the target | -0.04 | -0.07 | -0.09 | 0.36 |
| minus exposures to learn the target | 0.07 | 0.06 | -0.14 | -0.22 |
| participation ratio of the hidden activity | 0.06 | 0.09 | -0.13 | -0.35 |

**The best cheap early signal is small first-layer weights** (median absolute correlation 0.38 on the 20 new starts of q04, against 0.09 for world-model excess, 0.13 for held-back accuracy, 0.07 for exposures and 0.06 for the participation ratio; q06 supported). It was found after reading q02, then confirmed on data it had not seen. **Caveat that matters:** it separates ways of teaching, not runs of one way: inside one way the mean correlation with breadth is -0.03 over 40 cells (q04), +0.02 (q02). It marks a network that has few neurons and weight decay; it cannot tell a good run from a bad one of the same way. I found no signal that predicts a good run within one way. The world-model excess at half-learned (the cheapest) predicted nothing (0.06, 0.14, -0.01, 0.05).

## 7. Which ways of teaching to favour, with the numbers

1. **Grown from one neuron with weight decay, where held-back accuracy and cheap answering matter.** Held-back accuracy 0.92 / 0.90 / 0.91 / 0.63 against 0.72 / 0.52 / 0.88 / 0.44 for the large fixed network (arith / count / grid / bracket); it never merely memorised on arith or count and on bracket in 0 of 30 runs against 12 of 30 for fixed_alone; answering compute 3 to 22% of the large network's. Costs: 3 to 10 times more exposures to learn the target (1,650 to 2,485 against 215 to 550, except grid 139 against 54), and **the lowest durability** (0.01 to 0.08 on arith, count; 0.33 on bracket against 0.65). Its forward help is capacity (q05), so I do not count it as proof of deeper learning.
2. **Teaching related tasks and the target together** for durability and relearning: D 0.16 / 0.10 / 0.77 / 0.73 against 0.06 / 0.10 / 0.67 / 0.65 alone; R 0.72 / 0.70 / 0.88 / 0.92 against 0.61 / 0.60 / 0.34 / 0.89. Exposures to the whole batch are not higher than the target alone on arith, count and bracket (565, 234, 526 against 550, 215, 498).
3. **Related true tasks first, for the large fixed network, only where the target builds on them in a simple way**: it cut exposures to learn the target by 14% (count) and 11% (bracket) and the shuffled-answer control did not. It raised them by 13% on arithmetic and 9% on grids, and it never paid for itself in total exposures. Not a way to favour without the `stepping` agent's finding.
4. **The ordered code or one input per value for numbers, not one value on one input.** Scalar needed 1,294 exposures against 550 and 573 on arith, and on bracket 67% of its runs only memorised against 40% and 43%.
5. **Do not favour `aux_true` as a way to forward help or durability.** It raises the world-model score and nothing else.
6. **Do not favour the 8-neuron fixed network**: it did not learn the target in 6,000 steps on arith (0 of 30 runs) or bracket (1 of 30), and its forward help was the worst (-5.3 on arith).

## 8. The rule of no outside hands, and the rule that tasks must be true

**Ten questions of section 0** (answers for this experiment's code):

1. Task named only by values on the input neurons? **Yes.** The input holds the question and an instruction that describes the task (slots read, operations); there is no bare task number. I wrote the descriptions by hand for each task (a person's choice).
2. Answer neurons chosen by the network's own connections? **Yes.** One shared group of answer neurons for every task of a set; the highest wins. The extra output of `aux_true` exists only while learning.
3. Neurons switched off by a connection from another neuron? **Not applicable:** nothing is switched off when answering. A grown network's neurons are switched on by the growth rule during learning.
4. Every change while learning a written rule with compute counted? **Partly.** Adding a neuron is a written rule (no 1% fall of the loss in 60 steps) and its training is counted; the order of the tasks (related first, together, when to stop a phase) is chosen by me, the program, as the teacher. **No** for choosing what to practise.
5. Every setting the same for all tasks and fixed before the run? **Yes**, per design (rates 0.003 fixed, 0.03 grown; decay 0.003 grown, 0.01 `fixedwd`; wait 60), chosen by me on tuning runs (seeds 1 to 3) before registering.
6. Does the learner decide when a task is learned? **No.** The program checks that every training question is right and ends the phase (allowed for now by the ruling of 15 December).
7. Ordinary framework code with automatic gradients, saved and loaded with standard tools? **Framework: yes** (PyTorch, autograd). **Saved and loaded: no**; the networks live in memory and were copied in memory.
8. After loading, answers with nothing but the question and the instruction? **Not tested** (no loading); in memory the network is called with the question and instruction only.
9. Every claimed saving shown in seconds? **No.** Compute is counted by formula (multiplications and additions per step), not timed.
10. Separate networks as the comparison given the same rules? **Yes**: "from nothing" is a new network of the same design with the same rules; its design (size, coding, rates) was chosen by me.

**Tasks must be true (section 0a).** Every answer in every task is true. The task bank's rules were recomputed from their definitions in `ql_test.py` for the tasks I used (add4, B2, lit_less and lit_equal, count6), and the two tasks I defined myself are true by definition: `strip2` (count of lit cells in cells 4 to 6, the bank's count3 shifted) and `lit_equal` (the strips light the same number of cells). The only false answers anywhere are in the arms named `control_shuffled_related` and `control_grown_shuffled_related` (q05, and the shuffled-answer checks of q01): networks thrown away after the comparison and labelled as controls. No such network was kept or built on.

## 9. How sure I am

- **Solid:** the kit measures what it says in the known cases (169 of 170 checks); the world-model excess is unrelated to breadth inside every task set, on 30 random starts, repeated on 20 new starts before the first 10 were read; `aux_true` raises the excess and nothing else; the grown network's forward help does not need the content of the related tasks (q05, 40 runs each).
- **Fair:** the two-arm numbers (30 starts per row, but one design, one learning rate per design, one cap on steps); the early signal "small weights" (replicated on new starts for ways, not within a way).
- **Weak:** anything about durability. After two later tasks that share the answer neurons, durability is at the commonest-answer share on two of four sets for every way, so it cannot separate ways there. The world-model reader is one layer and one choice.
- **Not measured:** the expected cost to answer over task frequencies; calculator and bracket tasks beyond B2; networks with several hidden layers; a rule that keeps the weights small during learning (idea logged).
- **Tuning disclosed:** learning rates, the grown network's decay and wait, three swapped other-skill tasks (and4, or4, and3 learned in under 10 steps) and the five-fold reader were chosen on seeds 1 to 3 before q02 was registered. In the record of q03 the median absolute correlations for the participation ratio and for exposures are written as 0.27 and 0.19; the right values are 0.24 and 0.21 (the verdict does not change). The record of q06 was registered after I had seen q02, as said there.
- The code of `cell.py` was extended after q02 started (one more way for q05, and an option to return the network for q07); the ways of q02 and q04 were unchanged.

## 10. The command that would show me wrong

Under a minute (27 seconds measured), other random starts, writes only `results/check1.jsonl` (new name, no registered file touched), and cleans up in the second line:

```
cd /local/home/cmcol/projects/adaptive-intelligence && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 3 .venv/bin/python -W ignore growing_networks/work/qualities/exp.py run --out check1 --seeds 12390 12391 12392 12393 12394 --sets arith --ways fixed_alone aux_true related_first control_shuffled_related && .venv/bin/python -W ignore growing_networks/work/qualities/analyse.py check1 | head -12
rm growing_networks/work/qualities/results/check1.jsonl growing_networks/work/qualities/results/check1_summary.json growing_networks/work/qualities/tables_check1.md
```

It would show me wrong if `aux_true` came out with a breadth clearly above `fixed_alone`'s (by more than about 0.3 on average) while its world-model excess stays near 0.7.

## 11. What I would do next

1. Re-measure forward help for the grown networks against a baseline that starts with the same number of neurons (idea i355), so that content and capacity are separated for every way and not only in q05.
2. Repeat the hypothesis test with durability repaired: separate answer neurons for each skill, or a short practice of the target (the `durable` agent's lessons), so that durability varies.
3. A rule that raises the weight decay while forward help falls, and see whether breadth and durability both rise (idea i356).
4. Re-run the world-model test where the quantity must be used to answer a new task (for example teach a+b, then ask for a+b+c with a+b held as an input), which is the direction the owner's hypothesis points.
5. Ideas i355 to i359 are in the idea log.
