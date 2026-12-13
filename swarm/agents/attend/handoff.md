# Handoff: `attend` (round nine)

Started about 19:50 UTC, written about 20:35 UTC on 13 December 2026. Nothing is running. Code, logs and raw results are in `growing_networks/work/attend/` (212 KB, no weight files). Five experiments are registered with verdicts computed from predictions written before each run: `at001` to `at005`. Registered seeds are 9400 and up; tuning seeds were 9100 to 9102; a replication of the longer-sentence result used seeds 9800 to 9802 (dry run, nothing overwritten).

## The plain answer to the box

**Partly. A softmax group over the last few symbols, with one scoring circuit reused at every slot, did not let the network answer longer sentences it was never shown (three-term sums right: 0.07 of 512, where always guessing the commonest answer gives 0.09). It did let the network answer many more held-back three-term sums once an eighth of them were shown after a lesson on two-term sums (0.37 against 0.14 for a plain window of the same length), and more held-back `max` sentences (0.84 to 0.88 against 0.57 to 0.71). On held-back sums it answered a little more than a plain window (0.19 against 0.12 grown, 0.19 against 0.03 with room) but far below the 0.64 of a swapped-pair rule. It also cost 2.9 times the multiply-adds of a plain window to learn the language, and the shared scoring circuit failed to fit in the step cap on 4 of 10 seeds. A growth rule offered plain window neurons or this attention step chose attention 61% of the time, exactly as often as a coin did.**

## What was designed and what was found

Designed by me, built by hand: the whole attention step (form below), the position code that can extend to longer sentences, the choice of 3 heads of 2 numbers each, and the two candidates offered to the growth rule. The step is a ready-made part this round, as the brief said. Found: how many held-back questions it buys, what the shares look like, that it does not help zero-shot, and that the rule's choice was no better than random.

**The part** (`att.py`, numpy, private code). The window is the last W symbols (lag 0 is the symbol just read, here the `=`). Each symbol has a vector of 4 numbers shared everywhere. For head r: query q = Wq u0 (2 numbers, from the current symbol); key for the symbol at lag j = Wk u_j + j times a learned vector (2 numbers; the lag term is the position code); score = q . key; shares = softmax over the window slots that hold a symbol (slots before the sentence start are masked); head output = the sum of shares times the symbol vectors. The hidden neurons (tanh) read the current symbol and every head's output. Same Wq and Wk at every slot (this is the "reuse"); the control gives each slot its own Wk. Forward pass and gradient are written out exactly; against a finite difference (three configurations, shared, separate, window-only) the worst relative error was 3e-5. **Cost per question** (multiply-adds, W=4, 3 heads, 2 numbers per query and key, 24 hidden, 4-number symbols): per head 8 (query) + 32 (keys) + 4 + 4 (lag code and scores) + 4 (softmax counted as one per slot) + 16 (weighted sum) = 68, so 204 for three heads; hidden layer 96 + 288 (reading heads); output 24 x 18 = 432; in total 1020, against 792 for the plain window of 4 and 696 for fixed positions. **Stored numbers**: 887 against 833 (plain window).

Position code for longer sentences: the lag j times one learned vector, which is defined for any distance. The alternative, one learned vector per distance starting at zero, was also run; unseen distances keep zero.

## What every number counts

Sentences are those of rounds seven and eight (`a < b`, `a + b`, `a - b`, `next a`, `max a b`; digits 0 to 7; 235 sentences), read one symbol at a time; the target is the last symbol (the answer), as in round eight; the loss is on that symbol only. "Mastered" means every training sentence's last symbol is right. "Steps" are full-batch Adam steps. **Compute** is multiply-adds, with training counted as 3 forward passes and one forward pass per mastery check (every 10 steps), as in round eight; a window or attention network is charged for the one step that gives the answer. "Held-back" is a third of each kind (a different third per seed), answers asked after training on the rest; each number is the share of those sentences with the right last symbol, averaged over 10 seeds. Where I write "fixed positions" I mean round seven's network (24 hidden), run again in `at001` for the comparison.

## Results

### Step 2: does it learn the language (`at001`, refuted, seeds 9500 to 9509, cap 4000 steps)

| Network | Mastered | Median steps | Median compute | Ratio to fixed positions | Per-question multiply-adds | Stored numbers |
|---|---|---|---|---|---|---|
| fixed positions (24 hidden) | 10/10 | 80 | 4.1e7 | 1.00 | 696 | not counted |
| plain window of 4 (24 hidden) | 10/10 | 75 | 4.3e7 | 1.07 | 792 | 833 |
| attention, shared scoring (3 heads, 24 hidden) | **6/10** | 165 | 1.2e8 | **3.0** | 1020 | 887 |
| attention, separate scoring per slot | 9/10 | 110 | 8.2e7 | 2.0 | 1020 | 959 |

The registered prediction (attention masters at least 9 of 10) was refuted because of the 6 of 10. The four failures stopped at 3 to 4 thousand steps with training accuracy about 0.85 to 0.93 (tuning pilot); in `at004` (a different seed set, cap 6000) 11 of 12 fitted, one at 4240 steps and one at 1440. So the cap matters: some seeds take 10 to 50 times longer. Round eight's window of 4 was 1.14 times fixed positions; here the plain window is 1.07. Attention's extra is about 1.3 times per question (1020 against 792) and about 2 times in steps. Settings (3 heads of 2 numbers, 24 hidden, rate 0.05, lag code linear) are the cheapest of a 96-setting grid that fitted 3 of 3 tuning seeds (`tune1.py`).

### Step 3: held-back sentences (`at002`, refuted on 2 of 4 parts, seeds 9600 to 9609, weight decay 0.01, rate 0.03, cap 8000 steps)

Mean share of held-back sentences right, by kind (mastered seeds out of 10 in the first column):

| Network | Mastered | Hidden (mean) | less | add | sub | next | max | All |
|---|---|---|---|---|---|---|---|---|
| attention, 4 hidden | 10 | 4 | 0.81 | 0.40 | 0.24 | 0.30 | 0.88 | 0.62 |
| window, 4 hidden | 7 | 4 | 0.90 | 0.34 | 0.45 | 0.30 | 0.71 | 0.61 |
| attention, 8 hidden | 10 | 8 | 0.82 | 0.29 | 0.08 | 0.25 | 0.87 | 0.56 |
| window, 8 hidden | 10 | 8 | 0.84 | 0.11 | 0.12 | 0.20 | 0.57 | 0.44 |
| attention, 24 hidden | 10 | 24 | 0.82 | 0.19 | 0.08 | 0.15 | 0.84 | 0.52 |
| window, 24 hidden | 10 | 24 | 0.84 | 0.03 | 0.08 | 0.00 | 0.64 | 0.42 |
| attention, grown from 1 neuron | 10 | 9.3 | 0.83 | 0.19 | 0.10 | 0.15 | 0.72 | 0.49 |
| window, grown from 1 neuron | 10 | 7.1 | 0.86 | 0.12 | 0.22 | 0.10 | 0.60 | 0.47 |
| attention, separate scoring, 8 hidden | 10 | 8 | 0.81 | 0.17 | 0.12 | 0.35 | 0.81 | 0.52 |
| attention, separate scoring, 24 hidden | 10 | 24 | 0.80 | 0.14 | 0.07 | 0.15 | 0.86 | 0.51 |
| attention, separate scoring, grown | 10 | 7.7 | 0.84 | 0.20 | 0.12 | 0.15 | 0.83 | 0.54 |

Reading it. With room (24 hidden) the plain window memorises sums (0.03, as in round eight); the attention network answers 0.19, still memorising by the standard of a rule that would give about 0.64. Grown from one neuron with decay, attention and window both end around 0.12 to 0.20 on sums (round eight's squeezed window: 0.28; mine reaches 0.12 to 0.34 depending on size, with 4 hidden neurons the window fitted only 7 of 10 seeds). The clearest gain is `max a b`, where attention answers 0.72 to 0.88 against 0.57 to 0.71: finding the larger of two numbers at changing places is something the shares can do. Registered predictions: attention grown beats window grown on sums by 1.2 times: supported (0.19 against 0.12, medians 0.186 against 0.119); attention at 24 hidden answers 0.10 or less of sums: refuted (0.19); separate scoring grown answers under 0.8 times the shared one: refuted (0.20 against 0.19); attention grown fits at least 0.8 of seeds: supported.

### Step 4: longer sentences (`at003`, refuted on one of five parts, seeds 9700 to 9709; window of 6; 24 hidden; rate 0.03)

Trained on the 64 two-term sums, asked the 512 three-term sums with none shown ("zero-shot"); a network always giving the commonest answer scores 0.094.

| Network | Zero-shot | Steps, eighth shown (64) | Held-back, eighth shown | Steps, two thirds shown | Held-back, two thirds |
|---|---|---|---|---|---|
| attention, lag code linear, first lesson on two-term sums | 0.07 | 165 | **0.37** | 425 | 0.97 |
| attention, one learned vector per distance, after lesson | 0.10 | 120 | 0.28 | 265 | 0.96 |
| attention, separate scoring, after lesson | 0.08 | 120 | 0.30 | 430 | 0.97 |
| plain window of 6, after lesson | 0.09 | 50 | 0.14 | 245 | 0.67 |
| attention linear, from nothing | | 60 | 0.21 | 540 | 0.98 |
| plain window of 6, from nothing | | 40 | 0.06 | 1690 | 0.91 |

Zero-shot: none answered (all at the commonest-answer level). The position code that extends to longer sentences did not change that: the head can reach the symbol five slots back, but the neurons were never asked to add three numbers. The first lesson raised held-back accuracy with an eighth shown (0.37 against 0.21 from nothing for attention; 0.14 against 0.06 for the window) but did not shorten training (165 steps against 60: that prediction was refuted). Replication on seeds 9800 to 9802 (`at003_check.log`, dry run): attention linear after the lesson 0.40, window 0.145; zero-shot 0.07 and 0.11.

### Step 5: what the shares look like (`at004`, supported, seeds 9400 to 9411)

For the 64 addition sentences, at the moment the answer is predicted, mean share each head gives each slot [`=`, b, `+`, a] (shares add to 1 over the slots a head sees). Three seeds, all heads; the full set is in `at004_results.json`:

| Seed | Head 1 | Head 2 | Head 3 |
|---|---|---|---|
| 9400 | 0.00, 0.01, **0.52**, **0.47** | 0.14, **0.44**, 0.14, 0.28 | 0.17, **0.40**, 0.07, 0.36 |
| 9402 | 0.07, 0.40, 0.20, 0.33 | 0.10, 0.33, 0.09, 0.49 | 0.01, 0.09, **0.72**, 0.17 |
| 9410 | 0.06, 0.16, 0.07, **0.72** | 0.01, 0.07, **0.80**, 0.12 | 0.11, **0.75**, 0.01, 0.12 |

Across 12 seeds the median over seeds of the sharpest share was 0.65, the two number slots got a median of 0.69 of a head's share, and a median of 2 of the 3 roles (first number, second number, operator) had a head whose main slot it was. So the heads attend to the numbers and the operator, often with the weight split over two slots, and in the sharpest seeds (9410) one head per role. Heads are not tied to the same role across seeds. Averaged across seeds, as in `at001_results.json`, shares look flat (0.1 to 0.4) because the heads are interchangeable; do not read the average.

### Step 6: was reuse at every slot needed? (`at001`, `at002`, `at003`)

No, not here. Separate scoring weights per slot fitted 9 of 10 (against 6 of 10 shared) in half the steps (110 against 165), answered held-back sentences about equally (all kinds 0.51 to 0.54 against 0.49 to 0.52) and in the three-term test 0.30 against 0.37 with an eighth shown (the shared version slightly ahead; on the replication seeds 0.22 against 0.40). Separate weights cannot extend to a slot never trained, so they cannot be offered a longer sentence than the window they were trained with. In round six on the pointer task reuse was what let pairings never shown be answered. In this language I cannot show that: the held-back sentences are never unseen pairings of slots, and the window is only 4 slots wide. The test of reuse needs a task where the same relation holds at slots not trained.

### Step 7: could a rule have chosen it? (`at005`, refuted on 2 of 4 parts, seeds 9900 to 9909)

Offered a window neuron or a head with a new neuron, scored by the fall in loss on a quarter of the training sentences set aside, per multiply-add the candidate adds; every trial and slice test is in the bill. Weight decay 0.01.

| Rule | Fitted | Median compute to fit | Hidden | Heads | Share of additions that were a head | Held-back sums | Held-back max | Held-back, all kinds |
|---|---|---|---|---|---|---|---|---|
| scored (try both for 20 steps) | 10/10 | 1.19e8 (trials are 11% of this) | 4.8 | 2.3 | 0.61 | 0.12 | 0.72 | 0.46 |
| random coin | 10/10 | 1.27e8 | 5.0 | 2.4 | 0.61 | 0.12 | 0.59 | 0.44 |
| window neurons only | 10/10 | 7.8e7 | 5.5 | 0 | 0 | 0.07 | 0.50 | 0.40 |
| heads only | 10/10 | 1.33e8 | 4.6 | 3.5 | 0.98 | 0.12 | 0.70 | 0.46 |

The rule did pick attention most of the time (the first addition was a head on 6 of 10 seeds), but a coin did exactly as often and the result was the same, so the scoring is not what is working. Window neurons alone fitted every seed (my prediction that they would fail was wrong) with 1.5 times less work, because here the training set is only 120 sentences and 5 or 6 window neurons suffice. The head's gain shows in held-back `max` (0.70 to 0.72 against 0.50) and in held-back sums (0.12 against 0.07), but the rule pays 1.5 times the bill of window neurons for it. So the answer is no: this rule did not choose attention by evidence, and the evidence for attention is small on this language.

## How sure I am

- Attention costs about 3 times the compute of fixed positions to learn the language, sometimes does not fit within 4000 steps (shared 6 of 10): **medium** (10 seeds; the failure rate depends on the step cap and on the initial scales I set).
- Zero-shot longer sums: none answered: **high** (10 seeds and 3 more, every arm near 0.09).
- More held-back three-term sums with an eighth shown after a two-term lesson (0.37 to 0.40 against 0.14): **medium to high** (10 seeds plus 3 unused; a large gap, but one task, one set of sizes, and the registered steps prediction was wrong).
- Better on held-back `max`: **medium** (consistent over three experiments; one kind of sentence).
- Only slightly better on held-back sums (0.19 against 0.12 grown): **medium** (the spread over seeds is 0.0 to 0.5 per seed).
- The shares attend to numbers and operator: **medium**; which head does which differs by seed.
- Reuse not needed: **low**. The language does not test reuse.
- The growth rule's pick is not better than a coin: **medium** (10 seeds, one stall rule and two candidates).
- Everything here is tiny: digits stop at 7, 4-number symbol vectors, windows of 4 to 6; nothing says anything about real language.

## What I would do next

1. Test the reuse claim on a task where it must matter: train three-term sums only at windows up to 6 and ask sentences with the same pattern shifted by a leading symbol or longer, or add distractor symbols between the numbers (a language-like variation).
2. Make the shared scoring circuit fit reliably: smaller initial scores or a warm-up, to see whether the 4 of 10 failures are optimisation rather than design.
3. Give the neurons a way to add three numbers from the head outputs (more sums in training, or a sum-friendly number code) and retest zero-shot.
4. Score growth candidates on more than 20 trial steps and on a slice from a different kind than the training sentences.

## The one command that would most quickly show me wrong

About 5 minutes (3 seeds not used before, 9800 to 9802, a dry run writing only `at003_dry_results.json`). It shows me wrong if attention after a two-term lesson, with an eighth of the three-term sums shown, does not answer at least 1.5 times as many of the rest as the plain window of 6 (the registered claim: 0.37 against 0.14), or if any network answers three-term sums with none shown above 0.2.

```
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/attend && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 3 ../../../.venv/bin/python at003.py --dry --seeds 9800 9801 9802
```

The same `--dry --seeds ...` flag works for `at001.py` (about 15 seconds a seed), `at002.py` (about 8 seconds a seed), `at004.py` (about 20 seconds a seed) and `at005.py` (about 3 seconds a seed).

## A proposal for `wiki/Formal definitions.md`

Posted on the board. In short: an "attention step over a window" part with its inputs (the window of W symbol vectors, lag 0 the current), parameters (query matrix, key matrix, lag vector), output (a vector, the share-weighted sum of the window's symbol vectors), the exact forward and gradient, the cost (multiply-adds listed above), and a note that "reuse" means one key matrix for every slot.
