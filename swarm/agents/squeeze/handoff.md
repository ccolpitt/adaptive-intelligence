# Handoff: `squeeze`, round eight

Started 17:54 UTC, written about 19:20 UTC on 13 December 2026, on logical core 3. Nothing is running. Code, logs and raw results (small, no weight files) are in `growing_networks/work/squeeze/`; notes in `swarm/agents/squeeze/notes.md`, reading in `reading.md`. Nine experiments are registered (`sq001` to `sq009`), each with a verdict computed from a prediction written before it ran.

## The plain answer to the box

**Only partly. Where the held-back questions follow a short rule that a small network can only fit by finding it (sums and differences, comparisons), the network that does the least work while fitting its training questions did answer the most held-back questions: 3 hidden neurons answered 0.46 of held-back sums and differences against 0.03 for 20 neurons, and 1 neuron answered 0.94 of held-back comparisons against 0.75 for 20. But "small" is not enough by itself, and on two of the four tasks size does not matter at all: on the calculator the held-back answers stay at or below the commonest answer at every size, and on the pointer task a flat network answers 0.00 of held-back pairings at every size, while a softmax group (a part with the reuse built in) answers 0.97 to 1.00 at every size.** The way of squeezing that worked best is to grow from one neuron with weight decay 0.01 and stop at the first size that fits; removing connections afterwards cuts the work per question by 3 to 10 times at about the same held-back accuracy, and decay or an activity cost applied to a fixed large network do nothing.

**What was designed and what was found.** The tasks, the held-back sets, the network class and the list of ways of squeezing were chosen by me. Not designed: that a grown network with decay ends at 2 to 3 neurons on sums and answers 0.46 of held-back sums, that fixed networks of the same size usually fail to fit or answer 0.08, and that nothing helps the calculator. The softmax group's reuse across positions was built in by `pointer` in round six; I did not find it.

## What every number counts

- **Tasks** (all one hidden layer, answer chosen by a softmax over the possible answers, cross-entropy, Adam full batch, learning rate 0.03). "Sums and differences" (`sumdiff`): the 64 sums a+b and the 36 differences a-b with a at least b, on digits 0 to 7, 100 questions, 67 trained and 33 held back (a random third, a different third per seed); each symbol (digit, plus, minus) is one learned vector of 4 numbers shared across the three positions, as in round seven. "Comparisons" (`compare`): the 64 pairs of digits 0 to 7 with three possible answers (less, equal, greater), 43 trained and 21 held back, same layout. "Calculator" (`calc`): a op b with a, b in 0 to 3 and the operators plus, minus, times (48 questions), inputs one-hot; held back are the 4 of the 12 (operator, b) pairings with operator equal to (b + shift) mod 3, 16 questions, a different shift per seed. "Pointer" (`pointer`): four items of three values and a one-hot pointer (324 questions), answer is the named item's value; held back are the questions whose answer equals (pointer + shift) mod 3, a third (108), a different shift per seed.
- **Fits** means every training question is right, checked every 10 steps; training stops at the first such step (caps: 8000 steps for sums, 3000 comparisons, 4000 calculator and pointer). **Held-back accuracy** is the share of held-back questions whose answer is right, measured at that first fit, averaged over seeds that fitted; the tables also show how many of 10 seeds fitted. Seeds 8200 to 8209 for `sq001` to `sq004`, `sq006`; 8200 to 8207 for `sq007`; 8300 to 8309 for `sq005`, `sq008`, `sq009`; tuning only on 8100 to 8104; a third set 8500 to 8509 for the check below.
- **Work** is the number of nonzero connections used to answer one question (first-layer weights of live neurons, one bias per live neuron, output weights and output biases; a product neuron has two sums). **Stored** adds the nonzero symbol vectors. **Decay 0.01** adds 0.5 x 0.01 x the sum of squared first-layer weights and symbol vectors to the loss. **Activity cost** adds a coefficient times the mean over questions of the sum of absolute hidden activities. **Prune** removes the smallest-magnitude connections (a fifth, then a tenth, then a twentieth of those left) while 100 steps of retraining keep every training question right. **Grow** starts with one neuron and adds one when the loss has not fallen 1 percent in the last 200 steps and some training question is wrong; it stops at the first fit. The grown neuron starts with small output weights.
- **Simple rules**, scored on the same held-back questions (mean over seeds): "the commonest trained answer"; "copy the nearest trained question"; the **swapped-pair rule** (answer a op b from b op a if that is trained, for plus and times; for comparisons swap less and greater; else the commonest answer): sums and differences 0.38 (0.46 on the 8300 seeds), comparisons 0.73, calculator 0.60. A person's own rule ("do the arithmetic", "compare the numbers", "read the named item") would score 1.00 on all four. Commonest answer: sums 0.03, comparisons 0.38, calculator 0.24, pointer 0.25. Nearest trained question: 0.01, 0.51, 0.12, 0.20.

## Step 2: size against held-back accuracy (`sq001`, 10 seeds per cell)

Held-back accuracy, mean over the seeds that fitted, with the number of fitted seeds in brackets (no decay / decay 0.01). A dash means no seed fitted. Work per question is the same for both.

| Task (commonest / swapped-pair) | Neurons: work per question | no decay | decay 0.01 |
|---|---|---|---|
| sums and differences (0.03 / 0.38) | 3: 99 | - (0) | 0.36 (2) |
| | 4: 127 | - (0) | 0.16 (9) |
| | 6: 183 | - (0) | 0.08 (10) |
| | 8: 239 | 0.05 (4) | 0.04 (10) |
| | 12: 351 | 0.05 (10) | 0.05 (10) |
| | 20: 575 | 0.03 (10) | 0.04 (10) |
| | 40: 1135 | 0.03 (10) | 0.04 (10) |
| comparisons (0.38 / 0.73) | 1: 19 | 0.86 (9) | 0.90 (10) |
| | 2: 35 | 0.82 (10) | 0.83 (10) |
| | 4: 67 | 0.80 (10) | 0.85 (10) |
| | 8: 131 | 0.80 (10) | 0.84 (10) |
| | 20: 323 | 0.79 (10) | 0.82 (10) |
| | 40: 643 | 0.72 (10) | 0.75 (10) |
| calculator (0.24 / 0.60) | 3: 88 | 0.31 (1) | 0.23 (9) |
| | 4: 113 | 0.20 (4) | 0.28 (10) |
| | 6: 163 | 0.17 (10) | 0.20 (10) |
| | 8: 213 | 0.25 (10) | 0.24 (10) |
| | 16: 413 | 0.14 (10) | 0.15 (10) |
| | 32: 813 | 0.14 (10) | 0.13 (10) |
| pointer, flat (0.25 / none) | 4: 83 | 0.00 (10) | 0.00 (10) |
| | 8: 163 | 0.00 (10) | 0.00 (10) |
| | 16: 323 | 0.00 (10) | 0.00 (10) |
| | 32: 643 | 0.00 (10) | 0.00 (10) |

Reading it. (1) **Is the smallest best?** On sums, yes, but only where it fits: held-back falls from 0.36 (3 neurons, 2 of 10 fitted) and 0.16 (4 neurons, 9 of 10) to 0.04 at 8 or more, and decay is what lets the small sizes fit at all (no decay fitted none at 6 or fewer within 8000 steps). Seed by seed (10 seeds, `paired.py`, sizes at least three times apart), the smallest fitting network beat the larger one on 7, tied on 1 and lost on 2, by 0.16 on average with decay (without decay 4, 5, 1 and +0.02). On comparisons, held-back falls slowly with size (0.90 at 1 neuron, 0.75 at 40), seeds with the smaller network better 8 of 10 with decay, +0.05 on average. On the calculator the best size is 4 with decay (0.28 against 0.24 for the commonest answer, 10 of 10 fitted) but without decay at 4 only 4 of 10 seeds fit within the cap, and the edge over the commonest answer is within the spread over seeds. On the flat pointer network no size gets above 0.01. (2) **Is there a size beyond which it falls to chance?** Sums: yes, from 8 neurons the answer is at the commonest-answer level (0.03 to 0.05). Comparisons: no, even 40 neurons answer 0.72 to 0.75, above the commonest answer (0.38) and the nearest trained question (0.51), but below 1 neuron. Calculator: from 16 neurons it is below the commonest answer. Pointer: at chance or below (0.00) at every size, because the held-back pairings are never output for those pointers in training.
**Verdict of `sq001`: refuted**, because one of six parts failed: the calculator at 4 neurons without decay fitted only 4 of 10 seeds and the median counts a seed that never fitted as -1. The other five parts held (sums with decay, 6 neurons against 20: median 0.076 against the 0.045 needed, which is 1.5 times the 20-neuron median of 0.030; sums with decay at 20 neurons below 0.10; comparisons 2 against 40 neurons: 0.83 against 0.74; pointer at 32 neurons and at 4 with decay both below 0.10).

## Step 3: ways of squeezing (`sq002`, `sq006`, `sq008`, `sq009`)

Mean held-back accuracy over fitted seeds (fitted of 10), median work per question. Sizes for "large": sums 20, comparisons 20, calculator 16, pointer 16. "Small, decay" is 6, 2, 4, 4 neurons. `sq002` seeds 8200 to 8209.

| Way of squeezing | sums | comparisons | calculator | pointer (flat) |
|---|---|---|---|---|
| large, plain (the control) | 0.03, work 575 | 0.79, 323 | 0.14, 413 | 0.00, 323 |
| large + decay 0.1 | 0.04, 575 | 0.89, 323 | 0.16, 413 | 0.00, 323 |
| large + activity cost 0.03 | 0.03, 575 | 0.80, 323 | 0.16, 413 | 0.00, 323 |
| large, then remove connections | 0.05, **182** | 0.71, **28** | 0.14, **135** | 0.00, **35** |
| fewer neurons (small, decay 0.01) | 0.08, 183 | 0.83, 35 | 0.28, 113 | 0.00, 83 |
| grow from one neuron, no decay | 0.08 (8), 239 | 0.85, 19 | 0.22 (2), 100 | 0.02, 83 |
| **grow from one neuron, decay 0.01** (`sq006`) | **0.45 (10), 99** | **0.90, 19** | 0.17 (10), 63 | 0.00, 83 |
| grow, decay 0.01, then remove connections | 0.38 (10), 72 | 0.90, 19 | 0.17, 63 | 0.00, 41 |

Which gives the best held-back accuracy for the least work? **Growing with decay**, on sums and comparisons, at 99 and 19 connections per question, which is 6 and 17 times less work than the large network, and 0.45 against 0.03 on sums. **Removing connections** gives the largest cut in work at the same accuracy (sums 3 times, comparisons 12 times, calculator 3 times, pointer 9 times) and does not raise accuracy. **Decay or an activity cost at a fixed large size do nothing** (the large network is right on all training questions after 40 to 60 steps, before either penalty has acted; decay 0.1 on comparisons is the one exception at 0.89 against 0.79, not tested further). **Fewer neurons alone** helps sums only a little (0.08 at 6) because small fixed networks mostly fail to fit.
`sq002` verdict **supported** (all six parts). `sq006` verdict **supported** (all four parts).

**Replication on seeds not used before (`sq008`, seeds 8300 to 8309, verdict supported on all six parts).** Grown with decay 0.01: 0.46 held-back sums (10 of 10 fitted, work 99) against 0.03 for 20 neurons; decay 0.003: 0.32; decay 0.03: 0.43; decay 0.1: 0.33 (8 of 10 fitted); no decay: 0.08 (5 of 10 fitted); comparisons 0.94 against 0.75; calculator 0.15 (7 of 10 fitted) against 0.19. Two of the six parts passed partly because a run that never fitted counts as -1 (no decay, calculator); their honest readings are "no decay fitted 5 of 10 and answered 0.08" and "the calculator stays below the commonest answer (0.15 against 0.27)".
**A third seed set** (8500 to 8509, run with `--dry` so nothing is overwritten): grown with decay 0.01: 0.35, decay 0.03: 0.46, decay 0.003: 0.21, no decay: 0.10 (8 of 10 fitted), 20 plain neurons: 0.05; comparisons 0.90 against 0.76; calculator 0.23 (5 of 10 fitted) against 0.19. So the effect on sums replicates on 30 seeds in three sets; its size ranges from 0.35 to 0.46 depending on the seed set.

**Patience (`sq009`, seeds 8300 to 8309, verdict refuted on two of four parts).** Waiting longer before adding a neuron raised held-back sums: 0.31 at 100 steps, 0.46 at 200, 0.50 at 500, 0.56 at 1000, 0.55 at 2000, with the network ending at 3 or 4 (100), 3 (200, 500) and 2 neurons (1000, 2000, work 71) and 10 of 10 seeds fitting at every wait. The prediction that 500 steps would beat 200 by 1.1 times missed (0.497 against a needed 0.507) and the prediction that 2000 steps would cost fits was wrong (10 of 10 fitted within 24000 steps). The cost is training steps: median total steps 4100, 5500, 7900, 10200, 11500 for waits 100 to 2000, against 40 steps for a plain 20-neuron network (per-question work is lower, training work is higher).

## Step 4: kinds of neuron (`sq003`, seeds 8200 to 8209; verdict inconclusive)

Mean held-back accuracy over fitted seeds, calculator and pointer (all 10 of 10 fitted unless stated). Commonest answer: calculator 0.24, pointer 0.25.

| Neurons | calculator, adding / product | pointer, adding (from sq001) / product / softmax group (d = length of query and key) |
|---|---|---|
| 2 (d = 2) | not fitted (pilot, 5 seeds: 0 to 1 fitted) / 0.14 plain, 0.21 decay | not fitted (pilot) / 0.02 / 1.00 |
| 3 | 0.31 (1 of 10) plain, 0.23 decay / 0.22, 0.24 | not fitted (pilot) / 0.01 / 0.99 |
| 4 | 0.20 (4 of 10) plain, 0.28 decay / 0.15, 0.19 | 0.00 / 0.03 / 1.00 |
| 8 | 0.25, 0.24 / 0.16, 0.17 | 0.00 / 0.03 / n/a |
| 16 | 0.14, 0.15 / 0.21, 0.21 | 0.00 / 0.04 / n/a (6: 0.99) |
| grown from one | 0.22 (2 of 10) / 0.24 | n/a / 0.03 / 0.77 (d grown from 1) |
| 16 product neurons then pruned | | 0.16 at work 136 / 0.00 at work 36 |

**Does squeezing change round seven's finding?** No. Product neurons do not help held-back calculator pairings at any size (0.14 to 0.24 against 0.24 for the commonest answer) and give 0.01 to 0.04 on the flat pointer network at any size, with or without decay, grown or pruned. The softmax group answers 0.99 to 1.00 of held-back pointer pairings at every group size from 2 to 6, with or without decay (and 0.97 to 0.98 on seeds 8300 to 8309, `sq005`); it is already minimal, so squeezing has nothing to do. Grown from one (group length 1 fails, so it grows to 2) it answers 0.77 on average over 10 seeds (I did not look at the spread). This is about the part offered, not a discovery: the reuse across positions is inside the group.
The `sq003` verdict is **inconclusive** because the first prediction compares the product with adding at 4 neurons and adding fitted on only 4 of 10 seeds (median -1, and the rule for a "times" comparison refuses a negative). The other four parts (product at 16 below 0.15 on the pointer, and the group above 0.95 at 2 with and without decay and at 6) all held.

## Step 5: training on after the fit (`sq004`, `sq007`)

On sums, held-back accuracy does rise after the training sums are all right, but slowly and by little. With 20 neurons and decay 0.01 it goes from 0.04 at the first fit (55 steps) to 0.11 after 3000 more steps, 0.12 after 10000 and 0.14 after 40000 (8 seeds; best seed 0.36); decay 0.03 goes 0.04 to 0.11 after 40000; decay 0.1 stays at 0.04 to 0.05 and decay 0.3 never fits within 20000 steps; 8 neurons with decay 0.1 stay at 0.06 to 0.08. There is no sudden late jump to the 0.4 level that the grown network has at the first fit. The cost is large: 40000 more steps at 575 connections on 67 questions is about 700 times the work that fitted the training sums, for a gain of 0.10. **`sq004` verdict supported** (the mean gain after 10000 steps is under 0.10 at all four settings); **`sq007` verdict refuted** (I predicted a gain above 0.10 at 40000 steps; the mean was 0.098 for decay 0.01, 0.068 for 0.03). This test used decay on the first-layer weights and symbol vectors only, Adam rather than a decoupled decay and 20 or 8 neurons; a decay on every weight, other optimisers and a smaller table were not tried, and the published effect is from my memory (`reading.md`).

## Step 6: a rule for the growth rules (from the results above, not yet tested in the ladder)

1. **Stop growing at the first size at which every training question is right.** Do not go on to a "safe" larger size: held-back accuracy on sums and comparisons falls with size once the training questions are fitted (sums 0.46 at 3 neurons, 0.03 at 20; comparisons 0.94 at 1, 0.75 at 20), and the larger network is not needed for anything the training questions ask.
2. **Grow with weight decay (0.003 to 0.03; 0.01 was the best of five tried) on during growth.** Without decay the same rule fitted on 5 to 8 of 10 seeds and answered 0.08 to 0.10; with decay it fitted 10 of 10 and ended at 2 to 3 neurons. Decay at a fixed large size, and an activity cost, did nothing.
3. **Wait before adding.** A stall of 1000 steps rather than 200 gave 0.56 rather than 0.46 on sums at about twice the training steps. This one was not predicted correctly in size and rests on one task.
4. **When to shrink:** shrink after the fit only to save work, not to find rules. Removing connections while the training questions stay right cut work 3 to 12 times and never lifted held-back accuracy by more than 0.02 (sums 0.03 to 0.05; comparisons 0.79 down to 0.71). A grown network is already small: pruning it cut 99 to 72 connections on sums.
5. **Accuracy first, then work still holds as the project's ranking, but it is not the whole of it.** On the calculator and the flat pointer network, the least work does not give rules, and no way of squeezing did. Only a part that carries the reuse (softmax group) answers held-back pairings. A growth rule that has no such part on offer, or no held-back pairings in its score (see `pr004`), will not find one by minimising work.

## How sure I am

- Grown with decay answers about 0.35 to 0.46 of held-back sums and differences with 2 to 3 neurons, against 0.03 for 20: **high** (30 seeds in three sets, 10 of 10 fitted in each of the three sets for decay 0.01 to 0.03, same direction each time; the size of the effect depends on the seed set). That it is the decay in the grown schedule and not the size alone: **medium-high** (fixed 3 to 4 neurons with decay fit on 2 of 10 and 9 of 10 seeds within 8000 steps and the 3-neuron ones that fit answer 0.36, which agrees; fixed 6 neurons: 0.08). The grown network (0.35 to 0.46) is about level with the swapped-pair rule (0.38 to 0.46) on this mix, which covers only the sums, and well below a person's rule (1.00).
- Comparisons: a small network answers about 0.9 of held-back comparisons against 0.75 for a large one: **medium-high**. The effect is smaller and a one-neuron network answers 0.90 against the person's rule 1.00.
- Calculator and flat pointer: no way of squeezing helps: **high** for the pointer (0.00 to 0.04 in about 60 cells); **medium** for the calculator (best cells 0.28 against 0.24 commonest, 10 seeds, cap-sensitive; at 3 to 4 neurons without decay most seeds do not fit).
- Training longer: **medium**. One optimiser, one decay type, 8 to 10 seeds, up to 40000 steps; a late rise at larger scale is not excluded.
- Tuning: decay 0.01 and 0.1 and the sizes in the grid were chosen on the five tuning seeds (8100 to 8104), never on the evaluation seeds; the `sq008` and 8500-seed results are a clean check of that choice. The patience arm was added after I saw 500 against 200 in `sq008`, and `sq009` is its test.
- All networks are tiny, numbers stop at 7, and the held-back sets are one kind each. None of this says anything about large networks. Held-back accuracy is read at the first fit, so a run's time of fitting is part of the answer.

## The one command that would most quickly show me wrong

Seeds not used before (8500 to 8509), about 6.5 minutes on one core (measured 6 minutes 35 seconds), writes only `results/dry_sq008_<tag>.json`, registers nothing and does not touch any registered result file. It shows me wrong if the grown network with decay 0.01 does not answer clearly more held-back sums than the plain 20-neuron network (I saw 0.35 against 0.05) or does not fit on 8 or more of 10 seeds (I saw 10 of 10):

```
cd /local/home/cmcol/projects/adaptive-intelligence && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 3 .venv/bin/python -W ignore growing_networks/work/squeeze/exp.py sq008 --dry --tag wrongcheck --seeds 8600 8601 8602 8603 8604 8605 8606 8607 8608 8609
```

(The output lines `sumdiff|grow_wd0.01` and `sumdiff|plain_L` give fitted count, mean held-back accuracy and median work per question.) Use a different `--tag` each time; the same tag overwrites the earlier dry file only.

## Verdict table

| Experiment | What it asked | Seeds | Verdict |
|---|---|---|---|
| `sq001-size-vs-held-back` | held-back accuracy at each size, adding neurons, with and without decay, four tasks | 8200 to 8209 | refuted (calculator at 4 neurons did not fit on 6 of 10 seeds) |
| `sq002-ways-of-squeezing` | decay, activity cost, pruning, growth, fewer neurons | 8200 to 8209 | supported |
| `sq003-kinds-of-neuron-squeezed` | product and softmax group, squeezed | 8200 to 8209 | inconclusive (negative sentinel with "times") |
| `sq004-train-longer` | gain 10000 steps after fit | 8200 to 8209 | supported (no gain over 0.10) |
| `sq005-headline-on-new-seeds` | five headline contrasts on new seeds | 8300 to 8309 | refuted (calculator, 4 neurons, fitted 6 of 10, held-back 0.22 against 0.19 for 32 neurons but counted -1 in the median) |
| `sq006-grow-with-decay-then-prune` | growth with decay, then pruning | 8200 to 8209 | supported |
| `sq007-train-much-longer-small-decay` | gain 40000 steps after fit at decay 0.01 | 8200 to 8207 | refuted (mean gain 0.098 against 0.10) |
| `sq008-grow-with-decay-new-seeds` | growth with decay on new seeds, decay sizes | 8300 to 8309 | supported (two parts passed through the -1 convention, see above) |
| `sq009-how-patient-to-grow` | how long to wait before adding | 8300 to 8309 | refuted (500 against 200 steps short of 1.1 times; 2000 steps did not cost fits) |

Two flaws in my design, for the next reader: the -1 convention for a seed that never fitted makes a median or mean misleading on cells with many failures (`sq001`, `sq003`, `sq005` parts); the calculator held-back set (16 questions) is small, so one question is 0.06.

## Files

`growing_networks/work/squeeze/`: `sq.py` (tasks, network, training, prune, grow), `exp.py` (the nine experiments and the `--dry` mode), `registry.py` (the nine registrations), `tables.py` (tables from the result files), `paired.py` (seed-by-seed size comparison, unregistered), `cost.py`, `pilot1.py` to `pilot4.py` (unregistered tuning pilots on seeds 8100 to 8104), `patch*.py` (edit scripts), `chain*.sh` (the queues), `results/*_results.json` and `*.log`, `results/tables.md`.

## What I would do next

1. Put the growth rule in the ladder and the five-kind language network (grow from one neuron with decay, wait 1000 steps, stop at first fit) and compare held-back sentences with round seven's 0.42 chosen by a size grid.
2. Give the calculator and pointer a built-in reuse (softmax group or tied weights) and try the same growth with decay, to see whether growth plus decay can find the circuit when the group is offered together with adding neurons (extends `pr004`).
3. Try decay on every weight and decoupled decay for 100000 steps on sums, and a bigger table (digits to 12), to settle whether a late jump exists here.
