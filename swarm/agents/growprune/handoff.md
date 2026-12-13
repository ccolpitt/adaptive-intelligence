# Handoff: `growprune`, round ten

Started 21:21 UTC, written about 22:55 UTC on 13 December 2026, on logical core 1. Nothing of mine is running. Code, logs and raw results are in `growing_networks/work/growprune/` (no weight files); notes in `swarm/agents/growprune/notes.md`. Eleven experiments are registered, `gp01` to `gp11`, each with a verdict computed from a prediction written before it ran. No weight or checkpoint files were written anywhere.

## The plain answer to the box

**The policy found in finding C2 still works on true-or-false tasks of two and three inputs: on random starts not used before it learned the task on every one of 360 runs and ended at the proven smallest network (same number of hidden neurons and same number of connections) on all 360. What matters in it: how the new neuron is started (a neuron whose incoming strengths were trained to line up with the remaining error needed no more than 1 neuron and about 105 steps; random strengths needed 155 to 793 steps, sometimes extra neurons, and very small random strengths failed on 11 of 12 runs), and the test used to remove (a removal must be tested by training a little afterwards; testing without training left a surplus neuron on 3 to 5 of 12 runs). What does not matter on these tasks: how many candidates are tried (1 candidate is almost as good as 24), the order in which removals are tried, and how long to wait before adding. It does not yet reach the smallest network on larger tasks, because on four-input parity neither growing nor any fixed network I tried learned the task reliably, so there is no "smallest" to reach (the same on the calculator and on bracket task 1 with this trainer). Where growing from one neuron does learn a larger task (sums and differences, comparisons), it ends at 2 to 4 neurons and answers 0.35 (sums) and 0.88 (comparisons) of held-back questions, and waiting 1,000 steps instead of 200 before adding raised held-back sums from 0.35 to 0.59.**

Terms used throughout. A **hidden neuron** is a unit between the inputs and the answer. A **connection** is one strength between two units (biases are not counted, as in the smallest-network table `growing_networks/work/tasks/smallest_networks_summary.json`, which I call the **proven smallest network**). **Learned** means the network answers every question of the task right. A **step** is one pass of gradient descent over every question of the task (rate 0.5, squared error on tanh outputs with targets +1 and -1, as in the earlier rounds). **Compute** is the count of multiplications plus additions the network class counts for forward, backward and update passes, including the passes spent on trial removals. A **removal trial** is: make a copy of the network, remove one neuron or connection, train the copy for at most 300 steps, and keep the removal if every question is then right. A **run** is one random start (a seed) on one task.

## 1. The policy that was used, exactly (from the code)

Two different programs produced finding C2, and they differ. I name them so the report does not blur them.

| Choice | `gr007` (the "180 of 180" result: grow, then remove) | `gr005` (the "100 of 100 with exactly one neuron" result: a lined-up neuron) | Where in code |
|---|---|---|---|
| Training between additions | Full-batch gradient steps, rate 0.5, squared error, on every question | the same | `growth/ma.py` `train_mt`, `core/network.py` `gradient_step` |
| When a neuron is added ("stalled") | The error (mean squared error before the step) is not at least 1 percent lower than it was 200 steps ago, the task is not yet learned, and at least 200 steps have passed since the last addition. No gate. | The same test with 100 steps, plus a **gate**: skip the addition while the size of the gradient is still more than 5 percent larger than it was 50 steps ago (a sign the network is escaping a flat stretch by itself). | `ma.py` `train_mt` (`window`, `drop=0.01`, `gate`) |
| How many are added | One at a time. Capped at 6 hidden neurons. | the same | `max_hidden=6` |
| Where the new neuron's incoming connections come from | Every input and every existing hidden neuron | the same | `ma.add_node_for` |
| New neuron's incoming strengths | Random, normal with spread 0.1, bias 0 | Chosen by **candidates**: 24 candidate neurons, each with incoming strengths normal with spread 0.5 and bias normal with spread 0.3, are each trained for 80 steps (rate 0.5) to maximise the size of the covariance between the candidate's output and the error that remains (target minus the network's answer, with its mean over questions removed); the candidate with the largest summed absolute covariance over the outputs is kept (this is cascade-correlation's candidate step, Fahlman and Lebiere 1990, remembered, not re-read) | `growth/align.py` `candidate_node`, `add_aligned_node` |
| New neuron's outgoing strengths | Random, normal with spread 0.1, to every output | +0.1 or -0.1 to each output, the sign of the covariance, so the first effect reduces the error | same |
| What is removed afterwards (`gr007`) | First **neurons**: list hidden neurons by importance (how much the share of questions right falls when that neuron's output is forced to zero), least important first; for each, run a removal trial; on the first that passes keep it and start the list again; stop when none passes. Then **connections** (never biases): list by size of strength, weakest first; the same trial; repeat until none passes. | `gr005` removed nothing | `gr007_prune.py` `prune` |
| Does training continue after removal | Yes. Each trial trains the copy up to 300 steps (stopping as soon as every question is right), changing all remaining strengths; the kept copy is the retrained one. | | `retrain_ok` |
| Final check | Every question right | | |

Cost shape of this policy: in `gp01`, summed over 360 runs, growing took 3.2 million compute (lined-up start) or 24.4 million (random start), and removal took 52 million either way. About 94 percent of the lined-up policy's compute is removal trials.

`gr007` itself used the random start, not the lined-up one. C2 reads as if they were one policy; they were never run together before `gp01`.

## 2. Repeat of the original result (`gp01`, verdict supported)

Hypothesis, from C2: both policies learn every task and end at the proven smallest network. 9 tasks (and, or, same, different, (a and b) or c, (a or b) and c, a equals b with c ignored, b equals c with a ignored, odd number of three true), 20 random starts each (seeds 9100 to 9119, not used before), 2 policies, 360 runs in all.

| Policy | Runs that learned the task | Runs ending at the proven smallest hidden count and connection count | Median steps to learn, task "same" | Median compute, task "same" |
|---|---|---|---|---|
| Lined-up start, wait 100, gate, then remove neurons and connections | 180 of 180 | 180 of 180 | 105 | 256,550 |
| Random start (`gr007`), wait 200, no gate, then remove | 180 of 180 | 180 of 180 | 445 | 348,013 |

Fresh seeds, a second time (`wrongcheck.sh`, below, seeds 9950 to 9959 and 9960 to 9969, verdicts supported both times): the same.

## 3. How a new neuron is started (`gp02`, verdict supported; 12 runs per cell, seeds 9200 to 9211, wait 100 steps with the gate, no removal)

Hypothesis: a small random neuron is almost uncorrelated with an equality task's error, so it sits on a flat stretch (C2, `gr005`) and needs more steps and more neurons than a lined-up one. Every cell is the median over 12 runs unless stated; "extra" is neurons above the proven smallest hidden count. Tasks: same (needs 1 hidden neuron), parity of three (1), "a equals b, c ignored" (1).

| Way of starting the neuron | Task "same": runs learned / runs with exactly 1 neuron | Median steps, "same" | Median compute, "same" | "a equals b, c ignored": runs learned |
|---|---|---|---|---|
| Lined up, 24 candidates (the original) | 12 / 12 | 105 | 15,730 | 12 of 12 |
| Lined up, 96 candidates | 12 / 12 | 105 | 15,730 | 12 of 12 |
| Lined up, 4 candidates | 12 / 12 | 105 | 15,730 | 12 of 12 |
| Lined up, 1 candidate (the 80 training steps still happen; there is only no choice among candidates) | 12 / 12 | 105 | 15,730 | 10 of 12 (2 runs ended with 6 neurons) |
| Random strengths, spread 0.3 | 12 / 12 | 155 | 29,561 | 11 of 12 |
| Random strengths, spread 0.1 | 12 / 11 | 343 | 104,288 | 12 of 12 |
| Random strengths, spread 0.01 (small) | **1 / 0** | 4,800 | 10,775,810 | 1 of 12 |
| Copy of an existing neuron plus noise (spread 0.05; the first neuron has nothing to copy and is random) | 12 / 5 | 793 | 249,060 | 12 of 12 |
| Random incoming (spread 0.3), outgoing strengths zero, so adding changes nothing at first | 11 / 0 | 685 | 602,280 | 12 of 12 |

Reading it. (1) The lined-up start's benefit comes from the 80 training steps that line the candidate up with the error, not from choosing among 24: 1, 4, 24 and 96 candidates gave the same medians and the same neuron counts on "same" and parity of three, and only on the two "one equals another, third ignored" tasks did one candidate go wrong: it failed to learn "a equals b" on 2 of 12 runs and learned "b equals c" on all 12 but ended with 6 neurons on 2 of them (4 or more candidates did not). (2) Small random strengths (0.01) fail because the neuron's gradient is nearly zero there. (3) A zero outgoing strength is the worst working start, about 40 times the compute of the lined-up one. (4) A copy helps nothing on these tasks; most need only one neuron, so the first (random) neuron is the one that matters. A task that needs several neurons would test copying; none that I could get learned did (see section 6).

Verdict `gp02` supported on all five parts.

## 4. When to add (`gp03`, verdict refuted; 12 runs per cell, seeds 9300 to 9311, lined-up start unless stated, no removal)

Hypothesis, from M2 and common sense: a short wait mistakes slow progress for a stall and adds unneeded neurons; a long wait only costs steps; adding three at once ends with more neurons than needed. Task "same" (needs 1 neuron), median steps and compute; "neurons" is the number of hidden neurons at the end.

| Rule | Neurons at the end ("same") | Median steps | Median compute |
|---|---|---|---|
| Wait 25 steps | 1 on 12 of 12 | 30 | 5,080 |
| Wait 50 | 1 on 12 of 12 | 55 | 8,630 |
| Wait 100 | 1 on 12 of 12 | 105 | 15,730 |
| Wait 200 | 1 on 12 of 12 | 205 | 29,930 |
| Wait 500 | 1 on 12 of 12 | 505 | 72,530 |
| Wait 1,000 | 1 on 12 of 12 | 1,005 | 143,530 |
| Add 2 at once (lined up) | 2 on 12 of 12 | 102 | 15,018 |
| Add 3 at once (lined up) | 3 on 12 of 12 | 101 | 14,622 |
| Random 0.1, add 1 | 1 on 7, 2 on 5 | 458 | 160,457 |
| Random 0.1, add 3 at once | 3 on 12 of 12 | 213 | 117,343 |

The verdict is refuted because one part failed: I predicted wait 25 would end with more neurons than wait 200, and both ended with exactly 1 on every run. With a lined-up neuron the error is fixed within about 5 steps after the addition, so the steps to learn are always the wait plus 5, and a short wait costs nothing in size. Adding several at once always ends with that many neurons (they are not removed until the removal step). Not tested: a short wait with random starts (where I would expect extra neurons), and any task on which learning is slow but moving, which is where finding M2 found a long wait helps (see section 6 and `gp06`).

## 5. What to remove, and by what test (`gp04`, verdict supported; 12 runs per cell, 4 tasks, seeds 9400 to 9411)

All arms start from the same grown network per run, grown with the random-start rule (wait 200, no gate), because that rule ends with surplus neurons and so gives removal something to do (task "same": grown networks had 1 neuron on 6 runs, 2 on 4, 3 on 2). Tasks: same (needs 1), a equals b with c ignored (1), parity of three (1), (a and b) or c (0). "At smallest" means the proven smallest hidden and connection counts. Counts below are runs of 12, for "same" / "a equals b" / parity of three; compute is the median for "same" (growing alone: 97,864).

| What is removed, in what order, tested how | At smallest, "same" / "a equals b" / parity | Hidden count reached | Median compute incl. growing ("same") |
|---|---|---|---|
| Nothing | 6 / 0 / 5 | 1 to 3 | 97,864 |
| Neurons, least important first, 300-step retraining test (the original) | 12 / 0 / 12 | the smallest on every run; connections left over: 2 for "a equals b" (the neuron still listens to the ignored input) | 120,197 |
| Neurons, smallest outgoing strength first, 300-step test | 12 / 0 / 12 | the same | 120,197 |
| Neurons, least active first, 300-step test | 12 / 0 / 12 | the same | 120,197 |
| Neurons, tried in creation order, 300-step test | 12 / 0 / 12 | the same | 146,921 |
| Only the first neuron on the importance list is tried, then stop | 12 / 0 / 12 | the same | 120,197 |
| Neurons, least important first, **no retraining** before the test | 7 / 0 / 9 | surplus neuron kept on 5 of 12 runs ("same") and 3 of 12 (parity) | 97,922 |
| Neurons then connections, weakest first, 300-step test (the original) | 12 / 12 / 12 | the smallest, on every run | 338,797 |
| Neurons then connections, weakest first, **no retraining** | 7 / 12 / 9 | neurons as in the no-retraining row; connections reached the smallest | 98,338 |
| Neurons then connections, connection list ordered by strength times how active the source is, 300-step test | 12 / 12 / 12 | the same | 338,797 |
| Neurons then connections, connections tried in creation order | 12 / 12 / 12 | the same | 338,797 |
| Connections only, weakest first, 300-step test | 6 / 4 / 5 | surplus neurons stay (they lose connections but are not deleted) | 324,214 |

Reading it. (1) **The retraining step before the test decides neurons.** Without it a surplus neuron survives on 3 to 5 of 12 runs, because removing it breaks the answers until the others adapt. (2) **The order of trial does not change the result** for neurons, and on these tasks the first neuron on the list is always the surplus one, so trying only the first candidate gives the same final size at 18 percent less compute than "try each in turn". This is weak evidence: every task here needs at most one neuron, so there is never a case where the wrong neuron is first. (3) **Connection removal seems not to need retraining once the neurons are pruned**: in this table the no-retraining arm reached the smallest connection count on all 12 runs of "a equals b" (its other two columns are lower only because that arm also skipped retraining for neurons and kept surplus ones), at 98,338 against 338,797 compute for "same". The clean test is `gp10` below: retraining for neurons only, none for connections, 108 of 108 at the smallest. (4) Connections alone do not delete neurons. Verdict supported on all seven parts. (`gp04` gives only 12 runs per cell on 4 tasks.)

**A cheaper policy built from sections 3 to 5 (`gp10`, verdict supported).** Lined up with 4 candidates, wait 50 steps, neurons removed by the 300-step test, connections removed with no retraining. Nine tasks, 12 runs each, seeds 9900 to 9911, against the original policy on the same seeds:

| Policy | Runs learned | Runs at the proven smallest | Total compute over 108 runs |
|---|---|---|---|
| Original (lined up 24, wait 100, gate, 300-step test for everything) | 108 of 108 | 108 of 108 | 33,169,276 |
| Cheap (4 candidates, wait 50, 300-step test for neurons, none for connections) | 108 of 108 | 108 of 108 | 3,680,476 (11 percent) |

## 6. Larger tasks (`gp05`, `gp06`, `gp08`, `gp09`, `gp11`)

### Four-input tasks (`gp05`, verdict refuted; 10 runs per cell, seeds 9500 to 9509, at most 2,500 steps, cap 6 hidden neurons)

No proven smallest network exists for four inputs, so the comparison is with the smallest fixed-size network (neurons present from the start, random strengths with spread 0.3, no growth) that learned the task on at least 8 of 10 runs. Tasks: odd number of four true (parity4); a equals b and c equals d; (a and b) or (c and d); at least three of four true; the two-bit number x = 2a+b at least y = 2c+d; the high bit of x+y. "Original" = lined-up 24, wait 100, gate, 300-step test for everything. "Cheap" as in `gp10`. Cells: runs learned of 10, then hidden neurons at the end (median), then connections (median).

| Task | Smallest fixed network with at least 8 of 10 learned | Original policy | Random-start (`gr007`) policy | Cheap policy |
|---|---|---|---|---|
| a equals b and c equals d | 2 hidden (9 of 10; 15 connections) | 10 of 10; 1 hidden; 9 connections | 8 of 10; 1 hidden (median); 9.5 | 10 of 10; 1 hidden; 9 |
| (a and b) or (c and d) | 1 hidden (10 of 10; 9) | 10 of 10; 1; 5 | 10 of 10; 1; 5 | 10 of 10; 1; 7 |
| at least three of four | 0 hidden (10 of 10; 4) | 10 of 10; 0; 4 | 10 of 10; 0; 4 | 10 of 10; 0; 4 |
| two-bit x at least y | 0 hidden (10 of 10; 4) | 10 of 10; 0; 4 | 10 of 10; 0; 4 | 10 of 10; 0; 4 |
| high bit of x + y | 1 hidden (10 of 10; 9) | 10 of 10; 1; 9 | 10 of 10; 1; 9 | 10 of 10; 1; 9 |
| parity4 | **none** (0 to 4 hidden: 0 of 10 except 4 hidden 3 of 10) | **0 of 10** (6 hidden at the cap) | 0 of 10 | 0 of 10 |

On the five tasks that were learned, growing then removing ended at or below the smallest fixed network on every one, and for "a equals b and c equals d" it ended with 1 hidden neuron where fixed networks needed 2 (a fixed network of 1 hidden neuron learned it on 1 of 10 runs; the neuron exists, a random start does not find it). The cheap policy was 4 to 330 times cheaper in compute (218,854 against 2,808,852 on "a equals b and c equals d"; 290,496 against 1,179,572 on "(a and b) or (c and d)"; 1,386 against 452,586 on "at least three of four") and ended with 2 more connections on "(a and b) or (c and d)" (7 against 5). The verdict is refuted because of parity4 alone: I predicted at least 9 of 10 learned and at most 3 hidden, and none was learned.

**Why parity4 fails, tested twice, not answered.** `gp08` (verdict refuted; 6 runs, 12,000 steps): growing with cap 6 or 10 and wait 100 or 500, lined up or random start, learned 0 of 6 each; fixed networks of 4, 6, 8 hidden neurons learned 1, 1, 3 of 6. `gp11` (verdict refuted; 6 runs, 6,000 steps): switching to cross-entropy (finding C1's error) changed nothing for growth (0 of 6, lined up or random), and fixed networks of 4 and 8 hidden neurons learned 0 and 2 of 6. So on this task the growth rule is worse than a fixed network of 8, and neither the step budget, the neuron cap, the wait, nor the error is the cause by itself. I did not find the cause. Untested guesses: the networks reach a flat stretch with all neurons saturated; or plain gradient descent is the limit (the earlier calculator round used Adam, not this trainer).

### Sums, comparisons and the calculator, with held-back questions (`gp06`, verdict supported; 12 runs, seeds 8700 to 8711, round-eight network and task code, weight decay 0.01, imported unchanged)

Held-back questions are a random third of each task (a different third per run); **held-back share** is the share of those that the network answers right at the first step where every other question is right, averaged over runs that reached that point. Work is connections used per question. The calculator held back one third of the (operator, number) pairings. A cap on training steps applies (8,000 sums, 4,000 others; 24,000 where the wait is 1,000). "Fit" = every training question right.

| Choice (everything else the original: new neuron has random incoming strengths, outgoing 0.3 times smaller, wait 200) | Sums and differences: fit / held-back share / neurons / work | Comparisons: fit / held-back share / neurons / work | Calculator: fit / held-back share |
|---|---|---|---|
| Original | 12 / 0.351 / 3 or 4 / 99 | 12 / 0.881 / 1 / 19 | 8 / 0.133 |
| Outgoing strengths zero | 12 / 0.386 / 3 or 4 / 99 | same as original | 8 / 0.164 |
| Incoming strengths 10 times smaller | 12 / 0.386 / 3 or 4 / 99 | same | 3 / 0.188 |
| Copy of an existing neuron plus noise | 10 / 0.403 / 3 to 5 / 99 | same | 5 / 0.237 |
| Wait 1,000 steps | 12 / **0.593** / 2 or 3 / **71** | same | 12 / 0.141 |
| Original, then neurons removed by 100-step test | identical to original (nothing removable: growing stops at the first fit) | same | same |
| Original, then connections removed by 100-step test | 12 / 0.341 / 3 or 4 / 81.5 | same | 8 / 0.141 |

Reading it. (1) Growing from one neuron stops at the smallest size that fits, so there is nothing left for neuron removal to remove, and removing connections lowered work from 99 to 81.5 on sums (18 percent) for a change in held-back share of 0.01, which agrees with round eight (`sq002`). (2) A longer wait beat the original on sums by 0.24 (0.593 against 0.351, on the same 12 runs) at 1.8 times the steps (median 9,575 against 5,310), and ended with fewer neurons and less work; this is the only place where the wait mattered, and agrees with M2. (3) The way the new neuron is started moved sums by about 0.05 at most (0.351 to 0.403) and changed nothing on comparisons (the network has 1 neuron and no growth step happens). On the calculator, small incoming strengths and copies fit fewer runs (3 and 5 of 12), where the original fit 8. (4) The calculator held-back share stays at or near the commonest answer (0.24 on round-eight seeds) in every row, as in round eight; the best row (copies, 0.237) fitted on only 5 of 12 runs.

### Calculator and bracket task 1 on the core network (`gp09`, verdict refuted; 4 runs per cell, seeds 9800 to 9803, at most 4,000 steps, cap 12 hidden neurons)

Result: **0 of 4 runs learned** the calculator or bracket task 1 under any policy, and also 0 of 4 for a fixed network at the smallest size that the round-eight trainer (Adam, a different optimiser) learned on 8 of 10 runs (8 hidden for the calculator, 6 for bracket task 1, from `work/brackets/b001_results.json`). The core network's plain gradient descent with squared error does not learn these two tasks in 4,000 steps even at a size known to suffice, so this test says nothing about growing and removing on them. I did not try more steps or another optimiser, so I do not know whether the policy would reach the smallest network on them.

## 7. Several tasks in a row (`gp07`, verdict supported; 12 runs, seeds 9700 to 9711)

Three tasks taught one after another on one network with one output neuron per task: a equals b (c ignored), then b equals c (a ignored), then parity of three. Growth and lined-up starts as in section 1 for each new task. "All kept" = every task is right at the end (runs of 12). "Worst task" = the lowest task score at the end, averaged over runs.

| Way | All three tasks right at the end | Worst task, mean score | Hidden neurons at the end | Connections, median | Compute on the final network (teaching, plus the accepted removal trials for the removal rows), median / all removal trials spent, median |
|---|---|---|---|---|---|
| Teach each task on its own questions only; remove nothing | 0 of 12 | 0.83 | 3 on 10 runs, 2 on 2 | 30 | 582,384 / 0 |
| Teach with every earlier task's questions asked again each step; remove nothing | 12 of 12 | 1.00 | 3 on 12 | 30 | 2,919,127 / 0 |
| Remove after each task, a removal kept if the **newest task only** stays learned (trained on the newest task only) | 0 of 12 | **0.50** | 2 on 12 | 8 | 720,536 / 4,475,438 |
| Remove after each task, a removal kept if **every task so far** stays learned (trained on all tasks so far) | 12 of 12 | 1.00 | 4 on 12 | **17** | 1,248,741 / 21,235,404 |
| Teach all, remove once at the end with the all-tasks test | 10 of 12 | 0.96 | 3 on 10, 2 on 2 | 17 | 630,397 / 20,395,347 |

Reading it. (1) Removing with a test on the newest task alone damages earlier tasks, as predicted: no run kept all three, and the worst task averaged 0.50 of its questions right. (2) Removing with a test on every task so far keeps all three on all 12 runs. (3) The network ends **smaller in connections** (17 against 30) than the all-questions-again control, but not in neurons (4 against 3): removal after each task left the early tasks with fewer connections and the later tasks needed an extra neuron. (4) The removal trials cost 21.2 million compute, against 0.58 million for teaching without removal (36 times) and 2.9 million for the all-questions-again control (7 times); counting teaching plus all trials, the removal-after-each-task arm costs about 22 million, 7.7 times the control, for 13 fewer connections. Removal at the end (one pass) was cheaper than after each task (20.4 million against 21.2 million, almost the same) and left 2 of 12 runs with a task damaged.

## 8. The policy I recommend as the default, and how sure I am of each part

Default for a task with a small number of questions that can be tested exhaustively:

1. **Start each new neuron lined up with the remaining error**: train a few candidates (4 is enough) for 80 steps to follow the covariance with the remaining error, keep the best; outgoing strengths +0.1 or -0.1 in the direction that lowers the error. Sure: **high** for 2- to 4-input true-or-false tasks (`gp02`, 12 runs, three task types; `gp05`, `gp10`); a start from small random strengths (0.01) failed, from 0.1 to 0.3 worked but cost 2 to 40 times more compute. Not tested: tasks needing several new neurons, the question of whether 1 candidate is enough on those.
2. **Add one at a time; wait 50 steps** before deciding learning has stalled (for tasks like the boolean ones, where the error does not fall slowly before the new neuron arrives). Sure: **medium**: on every task I tried a wait of 25 to 1,000 ended with the same single neuron, so the shorter wait is only a saving of compute; M2 and `gp06` show a long wait (1,000) helps held-back sums, so use 1,000 where held-back questions matter and learning is slow. Adding several at once: **do not**; it ends with surplus neurons on every run (`gp03`).
3. **Remove neurons first, by trial with 300 steps of training before the test**, in any order (least important first is as good as any, and trying only the first on the list is cheapest). Sure: **high** that the retraining step is needed (`gp04`: without it a surplus neuron survived on 5 of 12 runs, `gp01`: 360 of 360 with it), **low** that order never matters (every task here needs at most one neuron).
4. **Then remove connections, weakest first; no retraining before the test is enough** once the neurons are pruned. Sure: **medium** (`gp04`, `gp10`, 108 of 108 at the smallest, but all on tasks with at most 1 hidden neuron).
5. **When several tasks share one network, test every removal on every task taught so far, and train on all of them during the trial.** Sure: **medium** (`gp07`, 12 runs, three tasks).
6. **Stop growing at the first size that fits when held-back questions matter** (M2), and remove connections only to save work, not to find rules (`gp06`: work 99 to 81.5, held-back share unchanged).

Not established: that the policy works on a task that needs several neurons (the only four-input task that needs more than 1, parity of four, was not learned by anything); that it works with another optimiser; that it works on the calculator and bracket task 1 (not learned in `gp09`, so not tested).

## What was designed and what was found

Designed by me: the nine two- and three-input tasks (from `gr007`), the six four-input tasks, the list of ways to start, wait and remove, the cheap policy (made from `gp02` to `gp04` before `gp05`), and the cut to 12 runs per cell in most experiments to fit the 150 minutes. Not designed, found: the two programs behind C2 differ (section 1); the number of candidates does not matter; a wait of 25 to 1,000 steps leaves the neuron count unchanged with a lined-up start; connection removal needs no retraining; parity of four is not learned by growing or by any fixed network I tried; removal tested on the newest task alone destroys an earlier task on every run.

## Things I am unsure of

- `gp02` to `gp04` used 12 runs per cell. Differences of one run in 12 should not be read.
- All tasks in `gp01` to `gp04` and `gp10` need at most one hidden neuron. Findings about order of removal, number of candidates and copying are therefore weak: a wrong order or a poor candidate can only matter when several neurons are needed.
- Parity of four was not learned by anything, so the claim "reaches the smallest network on larger tasks" holds for the five 4-input tasks that were learned and is untested for any task that needs more than one neuron.
- `gp09` shows only that the core network's trainer cannot learn the calculator and bracket task 1 within 4,000 steps; whether a longer budget would let the policy reach the smallest network is unknown.
- The compute numbers include the passes spent on removal trials but not the comparison of lists (importance, activity) and not the checks of mastery.
- Whether C2's win over plain training is partly the error: all runs here used squared error; finding C1 says a different error removes some stalls. For "same" growth is needed anyway (no network without a hidden neuron can learn it), but I did not test plain training with cross-entropy on tasks that need no hidden neuron.
- The compute columns in section 7 mix the accepted trials into the final network's counter and also list all trials separately, so they overlap; read them as orders of magnitude.

## What I would do next

1. Find why four-input parity is not learned, by watching the training curve of a single run, because it blocks every claim about tasks that need several neurons. Try Adam on the core network.
2. Re-run sections 3 to 5 on tasks that need two or more hidden neurons (for example find, from the smallest-network search, four-input tasks with proven smallest size 2 or more, then test copying, orders and the first-only shortcut there).
3. Rerun `gp09` with more steps or Adam to learn whether the policy reaches 8 hidden (calculator) and 6 (bracket task 1).
4. Test the wait of 1,000 on sums with the lined-up neuron (the squeeze-class network has no lined-up start).

## The one command that would most quickly show me wrong

Other random starts (seeds 9950 to 9969 by default; use another start number to avoid repeating mine), about 3 minutes on one core (measured 2 minutes 42 seconds), registers nothing, and writes only `results/dry_gp01_<tag>.json`, `results/dry_gp10_<tag>.json` and two `.txt` logs next to them (a different tag each time; the same tag overwrites its own earlier dry files only). It shows me wrong if any run of the nine tasks fails to learn or ends above the proven smallest hidden and connection counts, for the original policy (`gp01` lines) or for the cheap policy (`gp10` lines); the script prints a "NOT AT SMALLEST" line for every task where that happens, and prints both verdicts first (both were supported when I ran it).

```
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growprune && ./wrongcheck.sh mytag 9970
```

Sharper tests I did not run: the same command on 4-input tasks that need two neurons would show the "order does not matter" claim wrong; none of them is in the repository yet.
