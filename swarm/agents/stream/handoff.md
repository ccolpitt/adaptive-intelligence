# Handoff: `stream` (round eight)

Started 17:53 UTC, written about 19:00 UTC on 13 December 2026. Nothing is running. Code, logs and raw results are in `growing_networks/work/stream/` (small; no weight files).
Six experiments are registered, each with a verdict computed from the prediction written before the run: `sm001` to `sm006`. All reported seeds (8100 and up) differ from the tuning seeds (9100 to 9102).

## The plain answer to the box

**Yes: one network learned all five kinds of arithmetic sentence by reading one symbol at a time, and it can predict every next symbol, but remembering costs 1.1 times the work of fixed positions only if the memory is a short window of the last 4 symbols, and 5 to 6 times if it is hidden memory.**
A network that reads one symbol at a time and sees only the last 4 symbols (the first number, the operator, the second number and `=`; delayed connections on the *input*, no hidden memory) got the last symbol of all 235 sentences right on 10 of 10 seeds at 1.14 times the compute of the round-seven fixed-position network. Hidden memory worked on 10 of 10 seeds too (16 neurons each reading all neurons' last values: 5.4 times; 64 neurons each reading only its own last value: 6.5 times). A network with no memory, or a window of 3 symbols, failed on 0 of 10 even at 64 hidden neurons. A growth rule that starts with no delayed connection found memory (delayed connections were 81% of what it added, and switching them all off dropped the network from 0.99 to 0.08 of sentences right), but it needed about 84 times the fixed-position compute, and picking additions at random did as well.

## What every number counts

The sentences are those of round seven: `a < b = T/F`, `a + b = c`, `a - b = c`, `next a = b`, `max a b = c`, digits 0 to 7; 235 sentences (64, 64, 36, 7, 64). Each is read as symbols `start, a, op, b, =, answer` (`start, next, a, =, answer` for next), one symbol per step; at each step the network gives probabilities for the next symbol. One shared vector of 4 numbers per symbol, one hidden layer of tanh neurons, softmax, cross-entropy, full-batch Adam. **This is private code** (`sl8.py`, numpy, back-propagation through time, gradients checked against finite differences), not network 0.3's `run_stream`; run_stream is a general graph engine and too slow for the many sizes tried. A delayed connection carries a value from an earlier step: a *delayed input link* carries the vector of the symbol read 1 to 4 steps ago into one hidden neuron; a *delayed hidden link* carries a hidden neuron's value from the last step into another. "Window of k symbols" = delayed input links on every neuron for the k-1 previous symbols, no hidden links. "Own" = each neuron reads only its own last value. "Full" = every neuron reads every neuron's last value. **Compute** = multiply-adds performed (per symbol read: 4 x hidden + 4 x delayed input links + delayed hidden links; plus hidden x number of answer symbols where an output is used; training counts 3 times forward; each mastery test counts one forward pass). A window network is charged only for the step that gives the answer when only the last symbol is asked. The fixed-position network is `lang.Net` of round seven (24 hidden, learning rate 0.05, tuned on the same 235 sentences). "Mastered" = every training sentence's last symbol right (step 2: every determined position right). "Steps" = Adam steps over all sentences. Held-back = a third of each kind (different per seed), last symbol given the true earlier symbols. Settings were chosen as the cheapest of a small grid that mastered 3 of 3 tuning seeds (9100 to 9102).

## Results

### Step 1: the smallest memory (`sm001-smallest-memory`, supported, seeds 8100 to 8109)

| Design | Hidden | Delayed links (input + hidden) | Mastered | Median steps | Median compute | Ratio to fixed positions |
|---|---|---|---|---|---|---|
| fixed positions (round seven) | 24 | 0 | 10/10 | 80 | 4.1e7 | 1.00 |
| no delayed connection | 64 | 0 | 0/10 | | | |
| window of 3 symbols | 64 | 128 | 0/10 | | | |
| window of 4 symbols | 24 | 72 | 10/10 | 80 | 4.6e7 | 1.14 |
| window of 5 symbols | 24 | 96 | 10/10 | 75 | 4.9e7 | 1.20 |
| each neuron reads its own last value | 64 | 64 | 10/10 | 135 | 2.6e8 | 6.5 |
| all neurons read all last values | 16 | 256 | 10/10 | 160 | 2.2e8 | 5.4 |

Why a window of 3 cannot work: at `=` it sees `=`, `b`, `op` but not `a`. Four symbols is the least. So **the least memory is the delayed connection from the first number (3 steps back) to the answer**; hidden memory gets there by learning to carry the first number forward and costs 5 to 6 times as much because it needs more neurons and more steps. (Designed by me: window length 4 was predicted from the sentence layout, then confirmed. Found: that recurrent memory needs 16 to 64 neurons.)

### Step 2: predicting every next symbol (`sm002-predict-every-symbol`, supported, seeds 8200 to 8209, 3000 steps, all positions in the loss)

Position t means the loss on symbol t+1 given symbols 0 to t. The best possible loss at a position is the entropy of the next symbol given the whole prefix, with the 235 sentences equally likely; position 0 is the first symbol after the start (a digit, `next` or `max`), 1 the second, 2 the third (the second number, free), 3 and 4 are determined (`=`, then the answer). Mean training loss in nats (best possible in brackets):

| Design | pos 0 (2.157) | pos 1 (1.352) | pos 2 (1.951) | pos 3 (0) | pos 4 (0) | Determined positions right | Median steps to all determined right | Median compute then | Free-position gap (nats) |
|---|---|---|---|---|---|---|---|---|---|
| window 4 symbols, 24 hidden | 2.157 | 1.352 | 1.953 | 0.000 | 0.003 | 1.000 (mastered 9 of 10) | 300 | 1.0e9 | 0.003 |
| window 5 symbols, 24 hidden | 2.157 | 1.352 | 1.957 | 0.001 | 0.007 | 0.999 (10 of 10) | 290 | 1.1e9 | 0.007 |
| all-read-all, 24 hidden | 2.168 | 1.358 | 1.996 | 0.011 | 0.482 | 0.904 (10 of 10) | 335 | 1.5e9 | 0.062 |
| own value, 64 hidden | 2.160 | 1.356 | 1.979 | 0.001 | 0.059 | 0.994 (10 of 10) | 445 | 2.9e9 | 0.035 |

Free positions reach the best possible loss to within 0.003 to 0.06 nats in total. The determined positions are right on every sentence for window networks. The all-read-all network masters them at about step 335 and then **loses some of them by step 3000** (determined accuracy 0.90; worst seed 0.79; learning rate 0.06), so for it "first mastered" and "final" differ. I did not test a lower rate or gradient clipping (idea logged). The first-symbol loss 2.157 is only about the training set: it is a distribution over which sentence starts, not arithmetic.

### Step 3: the cost of remembering, and what the extra pays for

From the table in step 1: 1.14 times for a window of 4, 5.4 to 6.5 times for hidden memory, against fixed positions, for the last symbol only. The extra pays for: (a) the network reads the sentence as it arrives and gives a prediction at every step (step 2), which fixed positions cannot; (b) **longer sentences with no new input** (step 5). A window does not hide anything here: a window network is a fixed-position network that moves along the sentence, so the 1.14 is the price of that move, and hidden memory is the price of not fixing a window length beforehand. With all positions in the loss, the window of 4 needs 1.0e9 against 1.5e9 (all-read-all) and 2.9e9 (own value) for the same determined-positions criterion.

### Step 4: held-back sentences (`sm003-heldback-stream`, supported; `sm006-squeezed-recurrent-finished`, partly refuted), seeds 8300 to 8309 and 8600 to 8609

Mean accuracy on the held-back third (10 seeds, last-symbol loss), by kind:

| Design (learning rate 0.03) | Mastered | less | add | sub | next | max |
|---|---|---|---|---|---|---|
| window 4, 24 hidden | 10/10 | 0.79 | 0.03 | 0.03 | 0.05 | 0.57 |
| all-read-all, 24 hidden | 10/10 | 0.77 | 0.06 | 0.04 | 0.05 | 0.60 |
| window 4, 8 hidden, decay 0.01 | 10/10 | 0.84 | 0.04 | 0.11 | 0.05 | 0.49 |
| all-read-all, 8 hidden, decay 0.01 | 10/10 | 0.84 | 0.19 | 0.18 | 0.10 | 0.60 |
| window 4, 4 hidden, decay 0.01 | 8/10 | 0.82 | 0.28 | 0.35 | 0.40 | 0.64 |
| all-read-all, 4 hidden, decay 0.01 | 2/10 | 0.87 | 0.53 | 0.52 | 0.45 | 0.65 |
| fixed positions, 4 hidden, decay 0.01 | 8/10 | 0.87 | 0.24 | 0.43 | 0.15 | 0.57 |
| fixed positions, 24 hidden | 10/10 | 0.82 | 0.03 | 0.04 | 0.00 | 0.56 |

Reading as a stream does not change the round-seven pattern: room memorises (add 0.03 to 0.06), and squeezing answers some unseen sums (0.28 for the window, 0.24 for fixed positions, both below the swapped-pair rule 0.64 of round seven). The recurrent network with 4 hidden neurons answers more (0.53), but in `sm003` it mastered only 2 of 10 seeds in 8000 steps. `sm006` gave it 20,000 steps on 10 new seeds: it mastered 6 of 10 (training accuracy 0.994 on average, window 0.998, 8 of 10) and answered 0.49 of held-back sums against 0.31 for the window of the same size. So the extra is not only from stopping early, but **it is a weak result**: 10 seeds, a large spread (0.10 to 0.86 between seeds), and the prediction that it would master 7 of 10 was refuted. Settings came from a grid of 12 on the tuning seeds.

### Step 5: longer sentences (`sm004-longer-sentences`, refuted on speed, seeds 8400 to 8409)

Three-term sums `a + b + c = d` (digits 0 to 7, 512 sentences) after learning two-term sums. Zero-shot (none of the 512 ever shown): 0.055 (recurrent, 24 hidden) and 0.092 (window of 6 symbols, 32 hidden); the commonest answer is right for 0.10, so **it answers none**. Median steps to get every training sentence right, and held-back accuracy, with an eighth of the sentences shown (64) and two thirds (341):

| Design | Steps, an eighth | Held-back, an eighth | Steps, two thirds | Held-back, two thirds |
|---|---|---|---|---|
| recurrent from nothing | 40 | 0.07 | 415 | 0.85 |
| recurrent after two-term sums | 65 | 0.16 | 310 | 0.66 |
| recurrent after all five kinds | 105 | 0.15 | 390 | 0.82 |
| recurrent after shuffled answers | 40 | 0.06 | 385 | 0.19 |
| window from nothing | 40 | 0.07 | 185 | 0.89 |
| window after two-term sums | 40 | 0.16 | 190 | 0.66 |

A stream can be shown the longer sentence with no new input (a fixed-position network cannot), and learns it within 40 to 400 steps. The first lesson does **not** make it faster (65 steps against 40 from nothing, refuted) and gives more held-back sums only when few are shown (0.16 against 0.07, both low). With two thirds shown it gives fewer (0.66 against 0.85) because it stops as soon as the training sentences are right. Shuffled answers hurt a lot (0.19, 0.39), so it is the real two-term lesson that helps the small-data case.

### Step 6: can a growth rule find the memory? (`sm005-growth-finds-memory`, refuted, seeds 8500 to 8509)

Start with 2 hidden neurons and no delayed connection. After every 25 steps, if the loss on the last symbol fell by under 3% over 50 steps (3 blocks since the last addition), draw 2 new neurons, 4 delayed hidden links and 4 delayed input links, try each for 15 steps on a copy and keep the one with the largest loss fall per multiply-add it adds permanently ("scored"). Controls: "random" adds a random candidate with no trial; "ordinary" does the scored rule with only new neurons allowed. Compute includes the trials, cap 6e9.

| Rule | Mastered | Median compute (mastered) | Neurons | Delayed input links | Delayed hidden links | Share of additions that were delayed | All delays switched off | Hidden links off | Input links off |
|---|---|---|---|---|---|---|---|---|---|
| scored | 7/10 | 3.4e9 | 11.5 | 5.1 | 34.8 | 0.81 | 0.08 | 0.13 | 0.47 |
| random | 8/10 | 1.6e9 | 11.8 | 17.5 | 17.6 | 0.78 | 0.08 | 0.26 | 0.11 |
| only new neurons | 0/10 | | 24 (all) | 0 | 0 | 0 | | | |

(The last three columns are the mean fraction of the 235 sentences right after switching those links off without retraining.) The first addition was a delay on 10 of 10 scored runs. **Delays are needed and the rule finds that, but the scoring does not help**: random picking from the same pool mastered as often and used half the compute. The scored rule favours delayed hidden links because each adds only 1 multiply-add (an input link adds 4), so it ends with the hidden-memory design, not the cheaper window. It needed about 84 times the compute of fixed positions and 74 times that of the window found by hand. Designed: the candidate pool, the stall test and the 3% threshold (not tuned beyond a pilot of 3 runs).

## How sure I am

- A window of 4 symbols is the least memory and costs 1.1 to 1.2 times fixed positions; hidden memory 5 to 6 times: **high** (10 of 10 on 10 seeds each, separate tuning seeds; designs differ by factors well above run-to-run spread). The ratios depend on tuned sizes and the compute-counting rule (a window net is charged for one step).
- Free positions reach the best possible loss; determined positions are right: **high for window networks**; **low for hidden memory** (unstable at learning rate 0.06 in step 2).
- Held-back: stream equals fixed positions for large networks, **high**; squeezed recurrent network answers more, **low to medium** (underfit confound partly addressed; 6 of 10 mastered; large spread).
- Longer sentences: no zero-shot answers, **high**; no speed gain from a first lesson, **medium** (steps are at 30 to 100, near the 10-step check resolution).
- Growth finds delays but scoring does not beat random: **medium** (10 seeds, one pool and threshold, and "random" uses the same pool and stall rule).
- All networks tiny; digits stop at 7; nothing here says anything about real language.

## What I would do next

1. Try a lower learning rate or gradient clipping for recurrent networks in step 2.
2. Score growth candidates with the same trial length and per added weight; add a "window of k" candidate that adds all links at one lag at once, and see whether it finds the 46M-compute solution.
3. Train the squeezed recurrent network to a loss target rather than until all training sentences are right, and plot held-back sums against training loss.
4. Move the stream code to network 0.3 `run_stream` if it can be made fast enough, so the numbers can be compared with round six's 2.4 to 3 times.

## The one command that would most quickly show me wrong

Seeds not used before (8800 to 8802), about 3 minutes; it shows me wrong if the window of 4 symbols does not master on every seed at under 1.5 times the compute of the fixed-position network, or if the no-memory or 3-symbol window ever masters. It writes only `sm001_dry_results.json`, never the registered results.

```
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/stream && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 4 ../../../.venv/bin/python sm001.py --dry --seeds 8800 8801 8802
```

The same `--dry --seeds ...` flag works for `sm003.py` (about 90 seconds a seed), `sm004.py` (about 20 seconds a seed), `sm006.py` (about 20 seconds a seed); `sm005.py` takes about 3 minutes a seed.
