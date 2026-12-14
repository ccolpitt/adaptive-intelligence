# 20261214 Handoff: `growrules`, round eleven

Started 23:18 UTC on 13 December 2026, written about 01:30 UTC on 14 December, on logical core 1 only. Nothing of mine is running. Code, logs and raw results are in `growing_networks/work/growrules/` (no weight or checkpoint files anywhere); notes in `swarm/agents/growrules/notes.md`. Five experiments are registered, `gr01` to `gr05`, each with a prediction written before it ran and a verdict computed from it.

## 1. The plain answer to the box

**Yes on the first half, with a catch on cost; and sums reach 0.71, not much more.**

On tasks that need several hidden neurons, "start from one neuron, add a neuron when learning stalls, then remove what is not needed" ended at the smallest network known for a fixed-size network in 4 of the 6 task-and-neuron-kind cases (calculator and bracket tasks 1 and 2 with product neurons; calculator with adding neurons on 6 of 10 runs) and one neuron below it in a fifth (bracket task 1 with adding neurons); it failed in the sixth (bracket task 2 with adding neurons). A **hidden neuron** is a unit between the inputs and the answers. With product neurons (a neuron that multiplies two weighted sums of its inputs) it learned every question on 10 of 10 runs and ended with a median of 4 hidden neurons on the calculator (smallest known fixed network: 4), 3 on bracket task 1 (3) and 8 on bracket task 2 (8). With ordinary adding neurons it ended at 5 on bracket task 1 (smallest known fixed network: 6; one fewer), at 8 on the calculator but on only 6 of 10 runs (fixed: 8, learned on 7 of 10 runs by my trainer), and it never learned bracket task 2 within 8,000 steps (0 of 10; a fixed network of 16 learned it on 5 of 10).

On questions the network had never seen (a third of each task held back from training), the answer is **0.71 of held-back sums right** (a share of 33 held-back sum and difference questions, six runs, median; 0.03 is what guessing the commonest answer gives, so 0.71 is far better), reached with 2 hidden neurons under weight decay 0.03 and a wait of 1,000 to 3,000 steps. A large fixed network of 20 hidden neurons gets 0.03. Comparisons (less, equal, greater) reach 0.88 to 0.90 against 0.36 for guessing the commonest answer, with 1 hidden neuron. **On the calculator, bracket task 1 and bracket task 2 nothing helped**: every arm, adding or product neurons, fixed or grown, with or without pull or decay, was at or below the commonest-answer share (0.00 to 0.30 against 0.19 to 0.33). Those networks memorised their training questions.

The catch on cost: the removal tests, when each removal is tested by retraining, cost 42 times the compute of growing on the calculator (1.05 billion against 25 million multiplications and additions, product neurons, median over 10 runs). The cheap way (retrain only to test neuron removals, test connection removals without retraining) costs 0.7 times the growing compute, but leaves a third to a half more connections (143 against 95 on the calculator, 80 against 51 on bracket task 1, 73 against 55 on bracket task 1 with adding neurons). The hypothesis I registered, that skipping the retraining for connections would cost at most 10 percent more connections, was refuted.

### Words used in this document

- **Hidden neuron**: a unit between inputs and answers. **Connection**: one stored strength between two units, one per input of a neuron plus one bias per neuron plus the strengths into the answers; a connection set to zero by a mask counts nothing.
- **Learned**: the network answers every training question right. For the calculator and bracket tasks a question is right when every answer node has the right sign (the same test as findings K5 and L2). For sums and comparisons a question is right when the answer node with the largest output is the right one (as in finding M2).
- **Run**: one random start (a seed) on one task. **Held-back share**: the share of the held-back questions answered right, a number between 0 and 1, higher is better; the **commonest-answer share** is what you would get by always giving the most common training answer and is the bar to beat.
- **Step**: one pass of the Adam optimiser (a gradient-descent method that scales each step by recent gradient size) over all training questions, rate 0.03, loss cross-entropy (the usual loss for choosing among answers).
- **Compute**: a count of multiplications and additions. A training step costs 3 times the connections times the questions; a check costs 1 times that. "Growing" compute includes training the candidate neurons; "removing" compute includes every trial removal.
- **Weight decay**: each step, every first-layer weight is also pulled toward zero by an amount proportional to its size. **Steady pull toward zero** (the brief's idea): each step every weight is moved a fixed small amount (0.0001) toward zero, and a weight that reaches exactly zero is deleted for good; a neuron with no incoming or no outgoing connection is deleted.
- **Wait**: the number of steps the loss must fail to fall by 1 percent before a neuron is added.

## 2. The policy, exactly (from `growing_networks/work/growrules/gr.py`)

This is what was designed. It is one program, written for this round, on top of the ideas of findings C2 and O2.

1. **Network.** A fixed number of neuron slots (16 for most tasks, 24 for adding neurons on bracket task 2, 12 or 14 for some product cases), all switched off at the start except one. Each slot is an adding neuron `tanh(w·z + b)` or a product neuron `(u·z + c)(v·z + e)`; a run uses only one kind. One hidden layer, except bracket task 2 which uses two (second-layer neurons read the inputs and the first layer). Sums and comparisons read three symbol slots through one learned 4-number vector per symbol, shared by the slots (as in round eight). Connections are held at zero by masks.
2. **Training.** Adam, rate 0.03, full batch on the training questions only.
3. **When to add.** Every 10 steps record the loss. If at least `wait` steps have passed since the last addition (200, or 1,000 or 3,000 in the long-wait arms), some training question is still wrong, and the loss is not at least 1 percent lower than `wait` steps ago, switch on one more slot. Stop adding at the first moment every training question is right.
4. **How the new neuron starts (default, "lined up").** Four candidate neurons with random incoming strengths (spread 0.5) are trained for 80 Adam steps (rate 0.05) to maximise the summed absolute correlation between the candidate's output and the remaining error (target minus the network's answer probability); the best is kept, and its outgoing strengths are set to plus or minus 0.1 by the sign of its covariance with the error at each answer. The alternative ("random") uses incoming strengths of spread 0.5 and outgoing of spread 0.09. A new neuron reads every input and every switched-on neuron of the layer below it.
5. **Removal, default policy R1** (after the first fit): (a) rank the hidden neurons by how much the share of training questions right falls when the neuron's output is forced to zero, least important first; for each in turn, copy the network, delete that neuron, train the copy up to 300 steps at rate 0.01 (stopping as soon as every training question is right), and keep the copy if every training question is right; restart the list after each success; stop when none passes. (b) For connections: weakest first, delete one, check at once (no retraining) that every training question is still right, keep it if so; repeat sweeps until none can go.
6. **Other removal policies, all from the same grown networks** (gr03): R0 tests every neuron and every connection by 300-step retraining; R2 does the retraining on a random third of the training questions and then checks all; R3 deletes a batch at once (half of the neurons, or a quarter of the connections, least useful first) and halves the batch when the check fails, with 300-step retraining.
7. **Steady pull** (gr04): applied during growth from step 0 (rule "pull"), or only after the first fit ("post"), then kept for 1,500 further steps with weights reaching zero deleted, then, if a training question is wrong, trained on without pull for up to 1,500 steps.
8. **Decay** (gr04, gr05): the added loss `0.5 · decay · (sum of squares of first-layer weights and symbol vectors)`, decay 0.01 unless stated (as round eight).

## 3. What was found

All sizes come from runs that learned every training question. Seeds: 9500 to 9509 (gr01), 9500 to 9507 (gr02), 9600 to 9605 (gr04, gr05); none used before. A **pilot** on seeds 1 to 3, before registering, checked that the code reproduces the known sizes (4, 3 and 8 or 9 product neurons) and showed that a pull of 0.0004 per step during growth blocked fitting on sums, so I registered 0.0001.

### gr01: does it find the smallest known network? (verdict refuted, because one part of the prediction failed)

Prediction: product neurons reach the smallest known size on all three tasks, adding neurons on bracket task 1, and adding neurons do **not** learn the calculator. Supported on 15 of 16 parts. The refuted part: adding neurons learned the calculator on 6 of 10 runs, so the median of "learned" was 1, not below 1.

| Task and neuron kind | Runs that learned (of 10) | Hidden neurons at end, median | Smallest known fixed network (hidden); my fixed runs at that size learned on, and one smaller | Connections at end, median | Connections of a fixed network of the known size, median | Compute growing, median | Compute removing (R1), median | Steps to learn, median |
|---|---|---|---|---|---|---|---|---|
| calculator, product | 10 | 4 | 4; 10 of 10, one smaller 1 of 10 | 143 | 161 | 3.6e7 | 2.5e7 | 2,355 |
| calculator, adding | 6 | 8 | 8; 7 of 10, one smaller 4 of 10 | 148 | 213 | 1.2e8 | 6.2e7 | 6,940 |
| bracket task 1, product | 10 | 3 | 3; 10 of 10, one smaller 0 of 10 | 80 | 184 | 1.5e7 | 1.0e7 | 1,555 |
| bracket task 1, adding | 10 | 5 | 6; 9 of 10, one smaller 5 of 10 | 73 | 205 | 3.8e7 | 1.8e7 | 3,990 |
| bracket task 2, product (two layers) | 10 | 8 | 8; 10 of 10 | 353 | 544 | 8.5e8 | 1.1e9 | 3,305 |
| bracket task 2, adding (two layers) | **0** | none | 16; 5 of 10 | none | 656 | none | none | none |

Meaning: on every task where growing learns at all, it ends at or below the smallest known fixed size, with fewer connections than a fixed network of that size (143 against 161, 80 against 184). The growth rule is worse than a fixed network of the right size on two cases: adding neurons on bracket task 2 (0 of 10 against 5 of 10) and, narrowly, the calculator. The fixed networks one size below the known size learned on only 0 to 4 of 10 runs (bracket task 1 adding: 5 of 10), so the known sizes are close to the true minimum for this trainer.

### gr02: which choices of finding O2 matter here? (verdict refuted)

Eight runs per cell. Prediction: a random start needs at least 1.3 times the steps of a lined-up start (refuted: 2,420 against 2,280 steps on the calculator with product neurons, 1.06 times); the other four parts (three at a time ends with no more neurons after removal; order of removal changes nothing) were supported.

| Task | Variant | Steps to learn, median | Hidden neurons grown | after removal | Compute growing | Compute removing |
|---|---|---|---|---|---|---|
| calculator, product | lined up, one at a time | 2,280 | 4 | 4 | 3.3e7 | 2.5e7 |
| | random start, one at a time | 2,420 | 4 | 4 | 3.0e7 | 2.4e7 |
| | lined up, three at a time | **1,065** | 4 | 4 | **1.8e7** | 2.4e7 |
| | random start, three at a time | 1,145 | 4 | 4 | 1.2e7 | 2.5e7 |
| bracket task 1, product | lined up, one at a time | 1,555 | 3 | 3 | 1.5e7 | 1.0e7 |
| | three at a time | 990 | 4 | 3 | 1.1e7 | 2.2e7 |
| bracket task 1, adding | lined up, one at a time | 4,230 | 6 | 5 | 4.0e7 | 2.3e7 |
| | three at a time | 3,325 | 7 | 5 | 3.8e7 | 5.7e7 |

Removal order (importance, oldest first, smallest outgoing strength first), tried on surplus networks (random start, two neurons at a time, wait 100): the final number of hidden neurons was identical in every order on all three tasks (4, 3, 5). So on these tasks, as in O2, **how a new neuron is started and the order of removal do not matter**. What does matter, and was not in O2: adding three neurons at a time learned in about half the steps with less growing compute, because the wait is paid once instead of three times; removal then repairs the surplus on all three tasks (final size equal to one at a time), though removal itself costs up to 2.5 times more (bracket task 1 adding: 5.7e7 against 2.3e7).

### gr03: cheaper removal (verdict refuted, because of the connection counts)

Ten runs. Compute spent removing, median (multiplications and additions); connections at the end, median.

| Task | R0, retrain every test | R1, retrain neurons only | R2, test on a third of questions | R3, remove a batch, put back if needed |
|---|---|---|---|---|
| calculator, product: compute / connections | 1.05e9 / 95 | **2.5e7 / 143** | 8.8e7 / 143 | 1.0e8 / 151 |
| bracket task 1, product: compute / connections | 1.45e8 / 51 | **1.0e7 / 80** | 1.5e7 / 80 | 6.0e7 / 153 |
| bracket task 1, adding: compute / connections | 1.7e8 / 55 | **1.8e7 / 73** | 3.5e7 / 72 | 2.6e7 / 80 |
| calculator, adding (6 runs that learned): compute / connections | 1.46e9 / 104 | 6.2e7 / 148 | 1.9e8 / 143 | 1.5e8 / 164 |

Every policy left every training question right on every run (and the same number of hidden neurons, 4, 3, 5 and 8). The compute predictions held: R1 costs 0.02 to 0.11 of R0, R2 and R3 under 0.7 of R0. What failed: R0's retraining of connections ends with a quarter to a third fewer connections than R1 (95 against 143, 51 against 80, 55 against 73). So the cheap policy of finding O2 (no retraining for connections) is sufficient to **find the number of hidden neurons**, but not to find the smallest number of **connections**. R0 is 42 times growing compute on the calculator; R1 is 0.7 times. Bracket task 2 was run with R1 and R3 only (R0 and R2 skipped for time): R1 removal cost 1.1e9, more than growing (8.5e8) because each neuron trial retrains 243 questions; R3 cost 4.2e9 and left more connections (422 against 353).

### gr04: held-back questions (verdict supported on 8 of 8 parts, which were set with lenient thresholds, see "how sure")

Six runs per cell, seeds 9600 to 9605. Every cell shows the held-back share right, median over runs that learned, **after growing → after removal (R1)**. "-" means none of the six runs learned. The commonest-answer share is in the second column.

| Task and kind | Commonest-answer share | 20 hidden neurons fixed | Grown, wait 200 | Grown, wait 1,000 | With weight decay 0.01, wait 200 | decay 0.01, wait 1,000 | Steady pull, wait 200 | Steady pull, wait 1,000 | Pull only after first fit, wait 200 |
|---|---|---|---|---|---|---|---|---|---|
| sums and differences, adding | 0.03 | 0.03 | 0.08 → 0.12 | 0.09 → 0.11 | 0.32 → 0.35 | **0.59 → 0.55** | 0.06 → 0.06 | 0.11 → 0.08 | 0.08 → 0.11 |
| comparisons, adding | 0.36 | 0.81 | 0.88 → 0.90 | 0.88 → 0.90 | 0.88 → 0.88 | 0.88 → 0.88 | 0.88 → 0.81 | 0.88 → 0.81 | 0.88 → 0.81 |
| calculator, adding | 0.19 | 0.12 | 0.19 → 0.19 (3 of 6 learned) | 0.12 → 0.12 | 0.06 → 0.06 | 0.12 → 0.06 | 0.12 → 0.16 | 0.06 → 0.06 | 0.19 → 0.06 |
| calculator, product | 0.19 | 0.09 | 0.06 → 0.06 | 0.06 → 0.06 | 0.06 → 0.06 | 0.03 → 0.03 | 0.00 → 0.00 | 0.00 → 0.00 | 0.06 → 0.06 |
| bracket task 1, adding | 0.33 | 0.22 | 0.22 → 0.22 | 0.22 → 0.17 | 0.11 → 0.11 | 0.06 → 0.06 | 0.22 → 0.11 | 0.22 → 0.11 | 0.22 → 0.22 |
| bracket task 1, product | 0.33 | 0.11 | 0.11 → 0.17 | 0.06 → 0.06 | 0.06 → 0.06 | 0.11 → 0.06 | 0.06 → 0.11 | 0.00 → 0.11 | 0.11 → 0.11 |
| bracket task 2, adding | 0.32 | 0.25 | 0.28 → 0.27 (2 of 6 learned) | 0.29 → 0.28 (2 of 6) | none learned | none learned | 0.30 → 0.23 (3 of 6) | 0.28 (1 of 6) | 0.28 → 0.23 (2 of 6) |
| bracket task 2, product | 0.32 | 0.23 | 0.22 → 0.21 | 0.20 → 0.18 | 0.20 (1 of 6 learned) | 0.20 (1 of 6) | 0.16 → 0.14 | 0.17 → 0.17 | 0.22 → 0.21 |

Hidden neurons at the end (median, after removal): sums 8 without decay but **2 with decay 0.01 and wait 1,000** (3 with wait 200); comparisons 1; calculator 5 to 6 adding, 3 to 4 product; bracket task 1 4 adding, 2 to 3 product; bracket task 2 about 10 adding (2 of 6 learned), 6 to 8 product. The weight decay in these runs prevented learning bracket task 2 in 5 of 6 runs with product neurons and 6 of 6 with adding neurons.

What this says. (1) **The steady pull toward zero with deletion at zero did not help anywhere**: on sums it ended with 7 to 9 neurons and 0.06 to 0.11 held-back, no better than no pull, because Adam's steps (0.03) are far larger than the pull (0.0001) and few weights ever reach zero; the weights deleted by the pull were 158 left against 164 without it. Weight decay, which also shrinks the weights in proportion to their size, is what found the 2-neuron network. The registered hypothesis (pull does not beat decay) was supported, but only because the pull did nothing. A stronger pull could behave differently; I tried only 0.0001, and 0.0004 blocked fitting. (2) **A longer wait helps only together with decay** (0.32 → 0.59 on sums). Without decay a longer wait helped nothing (0.08 → 0.09). (3) A large fixed network answers 0.03 on sums and below the commonest answer on the three hard tasks. (4) Removal after growing mostly changed the held-back share by 0.04 or less (up on comparisons by 0.02, down 0.04 on sums with decay).

### gr05: how far can sums be pushed? (verdict supported)

Six runs per row, seeds 9600 to 9605, sums and differences, adding neurons, decay and wait varied. Prediction: decay 0.03 with wait 3,000 reaches at least 0.65 and decay 0.03 with wait 1,000 beats decay 0.01 by 5 percent.

| Weight decay and wait | Runs that learned | Held-back sums right after growing, median | after removal | Hidden neurons after removal | Steps to learn, median |
|---|---|---|---|---|---|
| 0.01, wait 1,000 | 6 of 6 | 0.59 | 0.55 | 2 | 10,800 |
| 0.03, wait 1,000 | 6 of 6 | 0.71 | 0.65 | 2 | 9,885 |
| 0.1, wait 1,000 | 6 of 6 | 0.52 | 0.53 | 3 | 13,935 |
| **0.03, wait 3,000** | 6 of 6 | **0.71** | **0.71** | 2 | 12,015 |
| 0.1, wait 3,000 | 6 of 6 | 0.71 | 0.68 | 3 | 16,700 |

Each held-back share counts 33 questions per run, so one question is 0.03. A held-back share of 0.71 is roughly 23 of 33 sums and differences right on questions never trained on. It is far above 0.03 and not close to the 1.00 that knowing arithmetic gives.

## 4. The map

For each task: the smallest network found (hidden neurons, connections after removal, kind of neuron), the held-back share in the best arm, and whether the network learned the rule or memorised. My labels: **rule** if the held-back share is at least 0.8 or at least 0.4 above the commonest-answer share; **partly** if it is at least 0.25 above; **memorised** if it is within 0.1 above the commonest-answer share or lower.

| Task | Smallest network found | Best held-back share (arm) | Commonest-answer share | Rule, partly or memorised |
|---|---|---|---|---|
| comparisons (less, equal, greater) | 1 adding neuron, 12 to 15 connections | 0.90 (grown, wait 200 or 1,000, after removal) | 0.36 | **rule** |
| sums and differences | 2 adding neurons, 59 to 63 connections | 0.71 (decay 0.03, wait 3,000) | 0.03 | **rule (partly, 0.71)** |
| calculator | 4 product neurons (143 connections, 95 with full retraining) or 8 adding | 0.19 (grown adding, 3 of 6 learned); 0.06 for product | 0.19 | memorised |
| bracket task 1 | 3 product neurons (80 connections, 51 with full retraining) or 5 adding | 0.22 (adding) | 0.33 | memorised |
| bracket task 2 | 8 product neurons, two layers (353 connections); adding not learned | 0.30 (adding, 3 of 6 learned) | 0.32 | memorised |

What the two tasks where it learned the rule have in common: each has a rule that a **single sum of the inputs** can express, and the held-back questions follow the same sum. In comparisons, the answer depends on the sign of "a minus b", a weighted sum of the two symbols' vectors. In sums, two such sums serve the answers. The calculator and the bracket tasks need the operator to choose which arithmetic to apply; the held-back questions here are whole pairings of an operator and a number, which no training question shows, so each pairing has to be answered by a rule that was never exercised. That fits the earlier finding (L2) that products do not help on held-back pairings. I did not test this explanation directly.

## 5. The rule of no outside hands

How it is met, from `wiki/Formal definitions.md` section 0 as quoted in `swarm/ROUND11.md`: everything the network does is decided by one PyTorch program with fixed rules. The stall test, the lined-up candidate step, the order of removals, the retraining test, the weight decay and the pull are all inside the program; no person or script chooses which neuron to add or remove, or switches a part off between tasks or at question time. The held-back questions are never read by any decision: the stall test, the stop at first fit, and every removal test read training questions only; held-back questions are scored after the fact. **Not met in full, said plainly:** (a) the number of neuron slots (16, 24 or 12) and the step cap (8,000, or 8,000 plus 16 times the wait) are set by me per task as a resource limit; the program stops there and the run counts as "not learned"; (b) the choice of neuron kind (adding or product) is set per run by me, not chosen by the program (finding N3 covers choosing); (c) the fixed-size networks (the known sizes and 20 hidden neurons) are controls whose size I chose, not part of the learner; (d) the program is Python control code around PyTorch tensors with masks (the masks implement "switched off" slots), not one `nn.Module` that trains by a single optimiser call, so the agent `nohands` should confirm that it can be rebuilt that way; I did not check. (e) the removal trials copy the network and test the copy; I count that as the learner's own rule, as in O2.

## 6. How sure I am

- **Solid** for gr01 sizes on product neurons (10 of 10 runs, the same medians as findings K5 and L2, and fewer connections than a fixed network of the same size in all five cells that learned) and for R1's neuron count; the numbers of connections under R0 and R1 are medians of 10.
- **Fair** for the claim that adding neurons never learn bracket task 2 under this growth rule (0 of 10 with at most 24 neurons and 8,000 steps; more steps or a longer wait were not tried for gr01).
- **Fair** for the held-back results: six runs per cell, a different third held back on each run (seed controls the choice of held-back pairings), and medians of 33 or 16 to 81 questions. Cells at 0.06 against 0.19 or 0.33 floors are below the commonest-answer share; I cannot separate them from each other.
- **Thin** for the sums push to 0.71: the two best rows (0.03 with wait 1,000 and 3,000, and 0.1 with wait 3,000) all read 0.71 after growing; gr05's first prediction threshold (0.65) was met on its own row, but I tried five settings on the same six seeds, so the best of five is biased upward. The weight decay and wait were chosen after seeing gr04's medians; gr05 was registered before it ran.
- The gr04 prediction set was lenient (several thresholds far from the results), so "supported" says little; the numbers in the tables matter, not the verdict.
- Both the pull strength 0.0001 and the layout of sums were fixed by pilot on seeds 1 to 3 before registration.
- I did not run bracket task 2 with R0 or R2 and did not test sums with product neurons or comparisons with product neurons.

## 7. The command that would most quickly show me wrong

On three random starts not used before (9700 to 9702), product neurons on the calculator and bracket task 1, the same policy; takes about 5 minutes on one core; writes only `growing_networks/work/growrules/results/gr01_verify.json` and a log; overwrites no registered result file. I predict: all runs learn, the calculator ends at 4 hidden neurons and bracket task 1 at 3, and fixed networks one neuron smaller learn on at most 1 of 3.

```
cd /local/home/cmcol/projects/adaptive-intelligence && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 1 .venv/bin/python -W ignore growing_networks/work/growrules/exp.py gr01 --seeds 9700 9701 9702 --tag verify --tasks calc B1 --kinds p
```


## 8. Result of the verification command

I ran it at 01:20 UTC (about 6 minutes). Prediction held on all three starts: the calculator and bracket task 1 were learned on 3 of 3 runs each, ended at 4 and 3 hidden neurons (every training question still right after removal), and fixed networks one neuron smaller (3 and 2) learned on 0 of 3 runs each, while fixed networks of the known size (4 and 3) learned on 3 of 3. Connections at the end after the cheap removal: 132 to 140 on the calculator and 75 to 79 on bracket task 1; with full retraining (R0): 92 to 101 and 53 to 54, the same pattern as gr03. Results: `growing_networks/work/growrules/results/gr01_verify.json`. This is three starts, so it adds little weight to the ten-run result.

## 9. What I would do next

1. Test whether a pull stronger than 0.0001, applied by shrinking toward zero in proportion to size after the first fit and then retraining, finds the 2-neuron sums network without weight decay.
2. Let the program choose the neuron kind (finding N3) inside this growth rule, and add three neurons at a time (found here to halve the steps).
3. Try bracket task 2 with adding neurons and more steps, and R0 on bracket task 2, to complete the map.
4. Test the explanation in section 4 on a held-back set that does not pair operators with numbers (hold back whole numbers instead).
