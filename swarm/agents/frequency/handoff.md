# 20261216 Handoff, `frequency`, round twelve: how does the expected cost to answer grow with the number of tasks, and can a learner make frequent tasks cheap?

Written 2026-12-16 for a reader who was not there. Experiments registered before they ran: `f001-growth-law`, `f002-uneven-frequencies`, `f003-automate-with-experience`. Code and rows: `growing_networks/work/frequency/` (`flib.py` network, task pool and counting; `f001_growth.py`; `f23_uneven_stream.py`; rows in `f001_rows.json`, `f23_rows.json`). No weights saved, nothing running.

## The plain answer

With the number of neurons fixed at 128, the expected cost to answer one question stays level as tasks are added: about 66 multiplications per question at 2 tasks, 58 at 16, 62 at 32 (medians over 6 random starts; a separate network for a task needs about 50). It neither grows like the number of tasks nor like its logarithm, so neither curve fits better than the other (the straight line and the logarithm each fit about equally badly, because there is almost nothing to fit). The level holds only while the 128 neurons are enough: at 64 tasks no start learned all 64 (50 to 57 were right), and the version that grows the network to 256 neurons learned all 64 but its gates did not close (about 160 of 256 neurons open per task, cost 1,441). A cost on open neurons that rises with a task's frequency lowered the expected cost by a median 6% (66.2 against 70.7), less than the 15% I predicted, with every task still right; a learner that works the frequencies out itself from a stream of questions lowered it by a median 3% and lost no task. Both predicted falls were refuted in size.

## What was designed and what was found

Designed: the pool of 64 true tasks, the instruction code, the cost counting, the frequency-weighted cost, the stream rule. Found: everything under "Results". The network is the round-eleven `experts` design (finding P3), copied into `flib.py` and widened; `experts/` was not changed.

**Tasks (all true by definition on the 256 pairs of 4-bit numbers a, b).** Four skills, 16 tasks each: product residue "(a x b) mod m is at least k"; sum residue; parity of 6 or 7 chosen bits; bit count "at least k (2 to 4) of 4 to 6 chosen bits are ones". The instruction is 15 numbers on ordinary inputs (4 for the skill, 11 for the parameters). Tasks are drawn balanced over the skills, so the number of skills is 2 at 2 tasks and 4 from 4 tasks on; **the growth law below is over the number of tasks K, with skills level at 4 from K = 4**. I did not vary the number of skills separately. Bit-count tasks need only 1 hidden neuron alone (they are linearly separable), so the pool is easier than round eleven's.

## Results

### Growth law (f001): expected cost to answer, equal task frequencies

Expected cost = multiplications to answer one question, averaged over the tasks (each weighted 1/K). "Loop" is the neurons doing the sums (9 per open neuron: 8 for its sum, 1 for its outgoing weight, +1). "Setup" is working out the switches and numbers for one instruction (15x16 + 16xH + 32 per open neuron + 16): 2,560 for H = 128. "Batch" spreads setup over 256 questions asked in a row for one task; "afresh" pays it for every question. Medians over 6 starts (seeds 12500 to 12505). Neurons H = 128.

| Tasks K | Starts with all K tasks right (of 6) | Median exposures (showings of each question) until the typical task is right | Open neurons per task | Loop cost | Batch cost | Cost, setup afresh each question | Separate networks' loop cost (one network each) |
|---|---|---|---|---|---|---|---|
| 2 | 6 | 59 | 7.3 | 66.3 | 76.2 | 2,602 | 52.8 |
| 4 | 6 | 67 | 6.9 | 62.9 | 72.7 | 2,587 | 52.8 |
| 8 | 6 | 95 | 6.6 | 60.6 | 70.5 | 2,577 | 53.3 |
| 16 | 6 | 136 | 6.3 | 57.5 | 67.3 | 2,563 | 49.9 |
| 32 | 6 | 163 | 6.8 | 62.2 | 72.0 | 2,584 | 50.2 |
| 64 | 0 (50 to 57 right) | 240 | 8.0 | 72.8 | 82.8 | 2,632 | 50.2 |

Fits (cost = a + b x K against cost = a + b x log2 K, per start, 6 to 7 points each): the ratio of squared errors, logarithm over line, has median 1.02 (per start 1.62, 1.01, 1.02, 0.89, 1.29, 0.77; below 1 would favour the logarithm). On start 1 the line is a = 67.8 plus 0.19 per task: 12 extra multiplications over 64 tasks. **So: level, and not distinguishable from slow growth of either shape.** One start (12503) at K = 32 never closed its gates (66 open neurons per task; the cost mean at K = 32 is 162 for that reason), which is a failure of the closing rule, not a property of 32 tasks.

Exposures: the typical task needed 59 showings of each question at 2 tasks and 163 at 32, rising with K; the slowest task needed 330 to 433 at K = 32. These are above the owner's aim of tens.

The larger network (H = 4 x tasks, 16 to 256; identical to H = 128 at K = 32):

| Tasks K | Neurons H | Starts with all right | Open neurons per task | Loop cost | Cost, setup afresh each question |
|---|---|---|---|---|---|
| 2 | 16 | 4 | 6.8 | 61.8 | 790 |
| 4 | 16 | 1 (16 neurons are too few) | 4.9 | 44.9 (not all tasks right) | 713 |
| 8 | 32 | 5 | 8.5 | 77.5 | 1,118 |
| 16 | 64 | 6 | 7.4 | 67.7 | 1,585 |
| 64 | 256 | 6 | 160 (5 of 6 starts; the sixth: 6.6) | 1,441 | 10,910 |

(At 2 to 8 tasks the 16 to 32 neurons were too few for some starts. Per-start values are in `f001_rows.json` and `f001_results.json`.) With setup worked out afresh for each question the cost grows with H, so with H growing in proportion to K the cost grows about like K (line fits better: squared-error ratio 4.6). That is the cost of the design (every gate logit is recomputed), not of sharing.

### What separate networks cost when counted fairly (item 2)

Separate side: one network per task of the smallest hidden size that learns it (search over sizes 1 to 24, two activations, two learning rates, three restarts; mean 5 to 6 neurons), plus a chooser that picks the network from the instruction: one layer of 15 x K multiplications and K comparisons. Chooser per question: 32 multiplications at K = 2, 960 at K = 64. Shared answering compute ratio (shared cost over separate cost; below 1 is cheaper; not a failure above 1):

| Tasks K | Loop only | Batch of 256 | Setup afresh each question, chooser per question |
|---|---|---|---|
| 2 | 1.37 | 1.53 | 30.7 |
| 8 | 1.23 | 1.40 | 14.3 |
| 16 | 1.15 | 1.32 | 8.4 |
| 32 | 1.21 | 1.35 | 4.6 |
| 64 | 1.45 (not all tasks right) | 1.53 | 2.45 |

The ratio with the chooser counted falls steadily as tasks are added (30.7 to 2.45) because the shared network's setup is fixed at about 2,600 while the chooser grows with K. Extrapolating the straight lines, the two cross near K = 160 tasks (about 50 + 16K equals 2,640). That is an extrapolation of a chooser I chose; a cheaper chooser would move it out. In the neuron loop and in a batch the shared network never wins in this experiment (1.15 to 1.5). Memory ratio (stored numbers, shared over separate including the chooser): 7.8 at 2 tasks falling to 2.65 at 32 and 1.7 at 64 (not all right). Learning compute ratio: 7.8 to 16 against the cost of each separate network's final run only, 0.15 to 0.27 against the cost including the size search (finding P1 pattern). Time in seconds on batches of 25,600 questions per task: shared 2.4 to 2.6e-8 seconds per question, separate dense networks 1.3e-8, so the shared network is 1.8 to 1.9 times slower, level in K (the count ratio and the time ratio agree in being level).

### Uneven frequencies (f002), 32 tasks, frequencies proportional to 1/rank^1.5 (most frequent task 44% of questions, 181 times the least), 6 starts (12510 to 12515)

Cost per open neuron for a task: 0.01 for every task (uniform), 0.01 x (32 x frequency)^0.5 (sqrt) or ^1 (prop), never under 0.0005.

| Learner | Expected loop cost over the frequencies (median) | Per-start ratio to uniform | Open neurons, 5 most frequent tasks | Open neurons, 16 rarest tasks | Starts with all 32 right |
|---|---|---|---|---|---|
| uniform | 70.7 | 1 | 7.8 | 6.6 | 6 |
| sqrt | 69.3 | 0.86 to 1.00 | 7.2 | 7.5 | 6 |
| prop | 66.2 | 0.78 to 1.03 (5 of 6 below 1) | 6.8 | 9.2 | 6 |

The expected cost fell by a median 6% (best start 22%, one start rose 3%), against my predicted 15%. The rare tasks paid (9.2 open neurons against 6.6); the frequent tasks saved about 1. The gain is small because a task cannot go much below its separate network's size (5 to 6 neurons) and the frequent tasks already sat at 7 to 8. Equal-frequency loop cost went up (62.7 to 73.6), as it should. Exposures to learn were the same (median 200). Verdict `refuted` (the 15% part); the all-right, rare-pay and exposure parts held.

### Automating with experience (f003), same 32 tasks and frequencies, 6 starts

Start: the uniform learner of f002. Stream: 8 chunks of 4,096 questions drawn by frequency. After each chunk, the learner works out frequencies from its counts, takes 300 steps at learning rate 0.003 with a cost per open neuron proportional to its frequency estimate (`auto`) or equal for all tasks (`control`), tests every task on all 256 questions every 25 steps, shows slipped tasks in full, and re-teaches them until none is wrong. Its estimate named the true 5 most frequent tasks on all 6 starts.

| Learner | Expected loop cost at start (median) | at end of stream | End over start, per start | Tasks lost at the end, at any test | Exposures during the stream |
|---|---|---|---|---|---|
| auto | 71 | 69.0 | 0.86 to 1.00, median 0.97 | none, none | about 5.5 million |
| control | 71 | 70.7 | 0.995 to 1.00 | none, none | about 6.5 million |

Only one start (12510) fell clearly (60.5 to 52.2); three did not move. The frequency rule gives a real but small fall (median 3%, against my predicted 15%), and the control confirms that continued training alone does nothing. Exposures here are huge because every fine-tune step shows 4,096 questions; this is not a baby-like count. Tasks stayed right, but only because of the repair step I added after a first trial (below).

**Tuned first, on dry seed 12590 with K = 16, before the registered runs:** a first version (learning rate 0.01, a test only after 300 steps) lost 4 of 16 tasks in the control and 1 in the auto learner; I changed to rate 0.003, a test every 25 steps and a repair loop. The registered predictions were written before that. The f003 script in the record's fingerprint is the first version; the one that ran is the final file.

## The rule of no outside hands (the ten questions of section 0)

Met in answering: only the question and the instruction come in, as ordinary inputs; gates are computed by controller neurons; real selection of columns in `answer_selected`. Met in learning: the frequency counter, the estimate, the fine-tuning, the test and the repair are code inside `stream_phase` with their compute counted (test compute included). Not met: (1) the program, not the network, says when a task starts (the instruction is given); (2) the chooser for separate networks is an outside hand by definition, I counted its multiplications but it does not exist as code; (3) in f002 the frequencies are given to the learner (the control had them only for choosing the all-right state to keep); in f003 they are estimated. (4) The "keep the best state" rule scores states with the true frequencies in f002, f003's start state too. Timing is the code's own wall-clock; no weights saved.

## The rule that tasks must be true

All 64 tasks are definitions of arithmetic or logic on the two numbers (sum, product, parity, count), answers computed by the same definition. No task has a made-up answer.

## How sure I am

Sure: the loop cost stays level to 32 tasks with 128 neurons (6 of 6 starts all right, 58 to 66 open at the median; one start fails to close at 32). Sure: the cost grows only if H grows, since setup scales with H. Fairly sure: frequency pressure helps a little (5 of 6 starts lower). Not sure: whether log or line fits, since the data are flat and the fits tie. Not tested: the number of skills as a separate variable (it was 4 from 4 tasks on), other frequency shapes, sizes between 128 and 256 neurons for 64 tasks, a cheaper chooser, a hierarchy of gates (which could give a real logarithm), and the K = 64 closing failure at 256 neurons (the gate cost 0.01 per open neuron was too weak for a larger network; I did not tune it). Six starts; the K = 64 H = 128 and H = 256 runs ended at the 8,000-step cap.

## The command that would show me wrong

Under ten minutes, other random starts, writes only a dry file (`f001_rows_dry.json`, which it removes with the next line):

```
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/frequency && taskset -c 5 env OMP_NUM_THREADS=1 ../../../.venv/bin/python f001_growth.py --dry --seeds 12590 --Ks 2,8,16,32 && rm -f f001_rows_dry.json f001_results_dry.json
```

Expect all tasks right and loop cost between 55 and 75 at every K. A loop cost above 100 at K = 32 on a start where all tasks are right and gates closed, or a cost falling below the separate network's 50, would show the level claim wrong.
