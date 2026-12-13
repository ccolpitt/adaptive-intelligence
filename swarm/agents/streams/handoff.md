# Handoff: `streams` (round six)

Started 01:56 UTC, written about 02:55 UTC on 13 December 2026. Nothing is running. Code, logs and raw rows are in
`growing_networks/work/streams/` (small; no weight files saved). Steps 1 to 6 of the brief are done, each as one registered experiment
(`st001` to `st006`), all on seeds 6000 to 6009, each with a verdict computed from the prediction written before the run.

## The plain answer to the box

**Yes in part, and not in the way the hypothesis hoped.** When a task the network knows from numbers is shown as symbols, the symbol version
reuses the existing hidden neurons completely (0 new neurons, against 5.5 from nothing, for the four tasks together) and takes fewer steps
(755 against 1,085 from nothing and 1,290 after a shuffled-answer warm start). The symbols' vectors do come to carry the meaning of the numbers
when order matters in the task (a shared 3-number vector per digit gives a rank correlation of 0.97 for "less" and 0.81 for "add" between
distance in value and distance between vectors, and about 0 for "equal"). But the overlap between number 3 and symbol 3 in the hidden layer is
caused mostly by having to give the same answers, not by the history: a network taught both ways of showing mixed together from nothing matches
the two channels as well or better than one taught numbers first.

## What each number counts

Hidden neurons: tanh neurons in the one hidden layer. A "question" is one set of inputs (for example `2 + 3 =`). Steps: full-batch Adam steps, every
question shown once per step. Compute: multiply-adds actually performed (a connection costs one multiplication and one addition on a question only
when its source value is not zero; training counts forward plus twice that for backward; every mastery test counts as a forward pass). Steps 1 to 4
and 6 use my own small code (`sl.py`, `emb.py`: softmax over 13 answer symbols, cross-entropy, Adam); step 5 uses network 0.3 unchanged
(`stm.py`: one-versus-all cross-entropy on 13 answer nodes, delayed connections, `run_stream`), and its compute counts are network 0.3's own, so
**do not compare compute between step 5 and the other steps**. Memory in steps 1 to 4 counts all 22 input rows in both arms (so it hides the
difference between channels); use hidden-neuron counts there. The tasks: "add" (digits 0 to 3, answer 0 to 6; digits 0 to 5 in step 6), "less",
"equal" and "succ" (b is a plus one), digits 0 to 7, answers Y or N. "Mastered" means every question right.

## Results, step by step

**Step 1, `st001-symbols-from-nothing` (supported).** A fresh network taught at fixed positions with one input neuron per symbol per position
masters every task on 10 of 10 seeds. Median hidden neurons, symbols against numbers: add 1 against 1; less 1 against 1; equal 4 against 2;
succ 4 against 3. Median steps: add 2,615 against 2,405; less 805 against 400; equal 615 against 1,600; succ 530 against 1,055. Median compute:
add 2.08 million against 1.91 million; less 2.56 million against 1.27 million; equal 7.8 million against 11.1 million. Caution: add and less need
only one hidden neuron because that neuron reads the sum (or the order) as a line and the answer layer cuts it into bins; "add from symbols" is
therefore not a lookup table.

**Step 2, `st002-embedding-meaning` (supported).** One 3-number vector per digit, shared by both positions, 8 hidden neurons, 4,000 steps. Mean
over 10 seeds of the rank (Spearman) correlation between |i - j| and the distance between the vectors of digits i and j, with the 95th percentile
of the same statistic under shuffled symbols (1,000 shuffles): equal -0.05 (null 0.36, above null on 0 of 10 seeds); less 0.97 (null 0.35, 10 of 10);
succ 0.12 (null 0.35, 2 of 10); add 0.81 (null 0.46, 10 of 10; add mastered on 8 of 10 within 4,000 steps). Untrained vectors give -0.04 to -0.08. In
"less" the vectors lie on one line ordered by value (|rank correlation| of the first principal direction with value 1.00). Table of the digit vectors
(seed 6000, first principal coordinate scaled to +-1; picture in `growing_networks/work/streams/digit_vectors.png`):

| digit | equal | less | succ | add |
|---|---|---|---|---|
| 0 | -0.15 | -1.00 | +0.36 | -0.84 |
| 1 | -0.40 | -0.68 | -0.07 | -0.89 |
| 2 | -0.69 | -0.41 | -0.96 | -0.38 |
| 3 | +0.69 | -0.14 | -0.70 | +0.27 |
| 4 | +0.14 | +0.13 | +1.00 | +0.85 |
| 5 | +0.98 | +0.40 | -0.40 | +1.00 |
| 6 | -1.00 | +0.70 | +0.66 | - |
| 7 | +0.42 | +1.00 | +0.12 | - |

So where order is needed (less, add), the digits line up by value; where only sameness (equal) or adjacency in a loop (succ, which needs only a
pairing rule) is needed, nothing orders them.

**Step 3, `st003-reuse-across-channels` (refuted: my prediction said a shuffled-answer warm start would be as good; it was not).** Four tasks on
one network, numbers first. Median new hidden neurons for the second way of showing: numbers then symbols 0 (from nothing 5.5; after shuffled
answers 1); symbols then numbers 0 (from nothing 5; shuffled 0). Median steps: numbers then symbols 755 (from nothing 1,085; shuffled 1,290);
symbols then numbers 755 (from nothing 2,430; shuffled 1,470). Single tasks: add after numbers 75 steps against 2,615 from nothing and 1,920 after
shuffled answers; less, equal and succ took no fewer steps than after shuffled answers (the shuffled control is itself a strong warm start there).
On seeds 7000 to 7004 (not used for registration) numbers then symbols: 600 steps against 1,850 from nothing and 2,150 shuffled; symbols then
numbers: 1,450 against 1,970 and 1,690, so the second order's advantage is not reliable. Total compute for the pair, first phase plus second phase,
1.63e8 against 1.93e8 for two separate fresh networks (ratio 0.85), but the network after the second phase has forgotten some of the first
(number accuracy 0.83, next step).

**Step 4, `st004-one-meaning-two-channels` (refuted: top-1 below 0.7, and the from-nothing control matched more).** After the four tasks were
taught from numbers, then symbols, then both mixed until every question of both was right (never needed new neurons in the mixed phase on the
numbers-first order; 0.6 on average the other order), the pattern of hidden activity for number v against the pattern for symbol v (centred, cosine,
averaged over questions containing the digit): same digit 0.64, other digits -0.09 (mean; median gap 0.83); the symbol with the most similar pattern is the right digit for
0.41 of digits (chance 0.125). Shuffled-answer first phase: gap 0.37, top-1 0.24. Mixed from nothing: gap 0.89, top-1 0.65, and 5 hidden neurons
against 5 for the numbers-first network. Symbols first: gap 0.67, top-1 0.45. Overall: same-meaning overlap exists but is mostly produced by sharing one
answer layer, not by learning order. Total compute of the whole numbers-first pipeline against two separate networks: 0.94 (median 1.8e8 against
1.9e8); mixed from nothing 0.81; shuffled warm start 2.85. Hidden neurons fire on 99% to 100% of questions in every arm (tanh, threshold 0.05),
so firing overlap is uninformative here.

**Step 5, `st005-symbol-stream` (supported).** Network 0.3 `run_stream`, symbols `a`, operator, `b`, `=` shown one at a time, answer asked at the
`=` step, a delay-1 connection from every hidden neuron to every hidden neuron. This cannot be done without remembering the first digit and
operator, so delayed connections are justified. It masters 10 of 10 seeds. Median over 10 seeds, fixed positions against stream: add: 4 against
5.5 hidden neurons, 1,275 against 1,140 steps, 1.03e7 against 2.43e7 compute (2.4 times), memory 149 against 192; four tasks together: 8 against 9
neurons, 1,645 against 1,650 steps, 2.9e8 against 8.7e8 compute (3.0 times), memory 285 against 338.

**Step 6, `st006-held-back-sums` (supported, but see the last column).** Add on digits 0 to 5: 24 sums trained, 12 held back, a different split
per seed, 10 seeds (120 held-back questions). All networks have 2 hidden neurons (what numbers need). Mean accuracy on held-back sums:

| Arm | Held-back accuracy |
|---|---|
| numbers | 0.91 (median 0.96) |
| symbols one-hot, same size | 0.08 |
| symbols with a shared vector per digit | 0.15 |
| numbers first, then symbols, all weights open | 0.37 |
| numbers first, then only the digits' vectors learned | **0.47** (median 0.50) |
| same with shuffled first phase | 0.07 |
| baseline: commonest trained answer | 0.07 |
| baseline: nearest trained question | 0.00 |
| baseline: swapped pair if trained, else nearest | **0.64** |

So the digits' vectors learned against a number-built network carry enough of the number's meaning to answer 0.47 of held-back sums, far above
chance (0.09), the two required baselines and the shuffled control, but **below the swapped-pair baseline** (a + b = b + a), and far below numbers.

## How sure I am

- Step 2 (vectors order by value in order-dependent tasks): high; the same on seeds 7000 to 7004 (less 0.97, add 0.72, equal -0.05).
- Step 3 and 4's direction on neurons: reuse of neurons (0 new) is high-confidence; the steps advantage holds for numbers then symbols on both seed
  sets, and is weak for symbols then numbers. The claim that the overlap is mostly produced by the shared answer layer: medium (one control, from nothing, and one
  size of network).
- Step 5 cost ratios (2.4 and 3.0 times): medium-high; one network layout.
- Step 6: medium; 10 splits, 12 questions each; the frozen-network arm gave 0.62 on seeds 7000 to 7009 (0.47 on 6000 series), so the exact figure moves by 0.15.
- All networks are tiny (1 to 10 hidden neurons) and the digits only go to 7: nothing here says anything about real language.

## The one command that would most quickly show me wrong (under 3 minutes, seeds I did not use)

```
cd /local/home/cmcol/projects/adaptive-intelligence && OMP_NUM_THREADS=1 taskset -c 2 .venv/bin/python growing_networks/work/streams/st006.py --dry --seeds 7000 7001 7002 7003 7004 7005 7006 7007 7008 7009
```

It takes about 25 seconds. It shows me wrong if "numbers first, then only the digits' vectors" is not far above the shuffled control and the
baselines on held-back sums. (I ran it: 0.62 against 0.02 for the shuffled control; numbers 0.96; one-hot 0.12; swapped baseline 0.67.) The same
flag `--dry --seeds ...` works for `st002.py` (25 s), `st003.py`, `st004.py` (2 min for 8 seeds). Note that a dry run overwrites the `*_results.json` file
next to the script; the registered results are in `growing_networks/records/experiments.jsonl`.

## What I would do next

1. Make the frozen-network symbol fit sharper: tie the digits' vectors across the two positions (an embedding, not 16 free rows) and test whether
   0.47 rises toward the numbers' 0.91 (idea in the log).
2. Test whether the mixed-from-nothing network shares more because of the answer layer: give the two channels separate answer layers and see whether
   overlap falls.
3. Larger numbers (digits 0 to 15) and a ReLU network, where "fires" is informative.
4. Stream with attention-like reuse of one circuit across positions (needs the module idea).

## Things to be careful about

- `st003`: my registered prediction was written after a 2-seed dry run on other seeds, so two of its five parts were chosen with that knowledge;
  they were refuted anyway.
- `st006`: the baseline "nearest trained question" scores 0 by construction (neighbouring sums differ). The informative baseline is "swapped pair".
- The shuffled warm start in `st003`/`st004` shuffles the answers among the questions of the first phase and trains for the real arm's number of
  steps; it need not master, so it also differs from the real arm in how good the first phase was.
- No weights were written anywhere; `.venv` unchanged.
