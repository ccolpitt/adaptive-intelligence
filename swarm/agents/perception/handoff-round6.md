# perception, round six handoff

**Answer to the question.** Yes for the join to number, partly for one shared meaning, and no for noise and lighting. A reader that counts lines in a picture can sit in front of a number part that already knows "less", "equal" and "add", and with no labelled picture pairs it answers "which picture has more lines" 93.5% right (two runs, 2,000 unseen picture pairs; the commonest-answer guess is 69%). Pictures of three lines, three dots, the digit 3 and the number 3 share part of their hidden neurons, not most of them. Training the board reader on noise and lighting helps but does not fix it.

## What happened, and when

An earlier agent with my name did the first 90 minutes (finished before the machine restart at 03:27 UTC on 13 December): code `perception/counting.py` and `perception/rungs.py`, experiments exp-090 to exp-094 (seeds in the 9000s), and the result files in `swarm/agents/perception/out6/`. The restart killed exp-094 (second run, half done) and exp-095 (one scratch arm only). I (after the restart, 14:24 to about 15:25 UTC, cores 2 and 3) did the following: re-ran exp-095 in full on seeds 9501 and 9502 (`out6/r2/exp095.jsonl`; the old partial rows are kept as `exp095_prerestart_partial.jsonl`); re-ran exp-094 part A on seed 9402 (`out6/r2/exp094.jsonl`, replacing the cut-off rows in `out6/merged/`); re-ran the exp-091 lines ladder on a new seed 9104 as a check; recorded all six verdicts (`experiments/record_round6_verdicts.py`); committed the code on branch `swarm/perception`.

**Check of the earlier agent's numbers.** The exp-095 scratch arm for seed 9501 reproduced the pre-restart rows exactly (46.0, 63.7 and 71.3% exact at 100, 300 and 1,000 counting pictures). The new seed 9104 gave 37.9, 56.8, 80.4 and 90.8% at 100, 300, 1,000 and 3,000 pictures against the earlier means of 46.4, 64.9, 82.5 and 92.5% (3 runs): the same shape, at or a little below the mean. Nothing contradicted.

## Results (every figure is the share of unseen test pictures answered exactly right unless said)

All tables: `swarm/agents/perception/out6/tables-final.md` (made by `summarise6.py out6/merged`). Code is private (a small convolutional reader and plain networks, not the shared network 0.3).

| Step | Result | Runs | Verdict |
|---|---|---|---|
| 1 Counting 1 to 7 lines (exp-091) | 44.2% at 100 pictures, 62.8% at 300, 82.0% at 1,000, 92.0% at 3,000, 93.9% at 10,000. Commonest-answer baseline 14.8%. Within one of the right count: 99.8% at 3,000. Dots alone: 99.2% at 3,000; mixed shapes 95.1%. Count 6 held back: 2.6% on count 6 (99.8% within one). Counts 6 and 7 held back: 0.0%. Squares held back: 17.2%. A lines-only reader on dots: 66.5% (not under 50% as predicted). | 4 (lines), 2 to 3 others | inconclusive |
| 2 Join (exp-092) | 0 labelled pairs: less 93.5%, equal 88.6%, add (exact sum) 81.3%. Reader plus fresh head at 100 pairs: less 89.5%; body from pair labels alone at 100 pairs 76.8%, at 1,000 pairs 90.4%. On the 6 pairs held back from the number head, less is 75.4% against 96.3% elsewhere. | 2 | inconclusive |
| 3 One meaning (exp-093) | In one network, the pattern of a number in the second hidden layer picks out the same number in another channel 49% of the time (chance 14%; 67% for the number 3), against 11% for four separate networks. Top-8 neuron overlap: 0.37 same number across channels, 0.11 different numbers, 0.07 chance. Raw firing sets do not tell numbers apart (65% of neurons fire, Jaccard 0.80 same against 0.68 different). Each channel names the number 90 to 100% right. So the channels share a part of the meaning in the middle layers, not "only the last layer", and not most of it. | 2 | inconclusive |
| 4 Lower rungs (exp-094, 095) | Pictures needed to pass 95% alone: light or dark 100, colour 100 (97.4%), edge direction 300, shape 300, shape and colour 300, high or low contrast not reached (81.9% at 1,000). Counting after the rungs, 600 steps: at 300 counting pictures 63.3% after real rungs, 63.6% from scratch, 65.9% after rungs with shuffled answers (exp-095, 2 runs). | A: 2, B: 2 (exp-095), 1 (exp-094) | inconclusive: rungs not all held at the end, but counting was flat |
| 5 Noise and lighting (exp-090) | Broad training (noise to 0.3, brightness ±0.3, contrast 0.3 to 1.5), whole boards right, 1,000 pictures: noise 0.3 13.5% to 47.0%; brightness -0.3 63.7% to 89.9%; +0.3 45.2% to 83.2%; contrast 0.3 69.7% to 86.4%; all hard at once 5.3% to 34.7%; board anywhere unchanged 96.2%. The curve at unseen cell sizes changed shape (size 9.5 fell 79% to 24%). | 2 (round five: 3) | refuted (the 80% noise target was missed) |

Before the restart: everything except the exp-095 numbers, the seed-9402 part A rows and the seed-9104 recheck. After: those.

## Reading it
- Counting works from thousands of pictures, not tens, and needs the count to appear in training: a count never shown gets no answer (0.0%), though 99.8% of answers are within one. It carries across shapes only loosely (dots from lines 66.5%).
- The join takes the zero-label case from near the guess level to over 90%, but a body trained on 1,000 labelled pair pictures catches up (90.4% on "less").
- Lower rungs do not make counting cheaper even when harder and with a shuffled control (exp-094 and exp-095 agree). The rungs are also hard to keep: edge direction ended at 44% and 32% right after later rungs even with mixed lessons.
- Not done: step 6 (two pictures a moment apart, "how many moved"), and noise and lighting training for the counting reader.

## How sure I am
Fairly sure of the counting curve and the join at 0 labelled pairs (replicated on 2 to 4 seeds, same shape). Less sure of the one-meaning number (2 runs, 100 pictures per number per channel, one architecture). Weakly sure that rungs do not help counting (only one rung order, 600 counting steps, shuffled control arm itself noisy: 59.5 to 72.3% at 300 pictures).

## Command that would show me wrong (about 6 minutes, one core, unused seed)
```
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/perception && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 2 ../../.venv/bin/python experiments/exp_091_count_pictures.py run --out $KIROCREW_SCRATCH/chk --seeds 9105 --quick
```
It would show the counting curve wrong if lines at 3,000 pictures falls well under 90% or at 100 pictures goes above 60%. (The seed-9104 `--quick` run trained for 4.5 minutes in total: 60 s for each of 100, 300 and 1,000 pictures and 97 s for 3,000.)

## Next
Teach the counting reader with broad noise and lighting; try step 6; try keeping rungs by lowering the learning rate on the body instead of mixed lessons.
