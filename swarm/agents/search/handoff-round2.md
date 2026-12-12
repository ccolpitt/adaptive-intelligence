# Handoff, round two: search (started 03:05 UTC, written 04:55 UTC)

## The answer

**Search ties the hand-written rules and rediscovers their ingredients. It does not beat them on tasks mastered.**
The single best strategy by the found-on score is clearly worse than the hand-written rule (0.65 of tasks
mastered against 0.82 on new three-input sequences). The average of the ten best is level with it
(0.81 against 0.82). Where search does better is size: 0.22 hidden nodes above the smallest known network
against 1.10 for the hand-written rule, with about the same number of examples (0.243 against 0.228 of the budget).
Carry-over is the weak point: it shows on three-input sequences and does not carry to four inputs.

Registered experiment `s100-search-with-carry-over`: **refuted** (2 of 4 parts refuted; see "Caveat on the verdict").

## What was done

- **Family widened** (`space2.py`, `engine2.py`): round one's 15 choices plus two new ones, an *aligned* start
  for a new node (best of 32 random directions by correlation with the remaining error; strengths out +-0.1) and a
  *gate* (grow only if the size of the correction is not more than 1.05 times its value 25 steps earlier).
  The family already had "a new skill may read old nodes" (`reuse`), freezing by dependence (`freeze_f`) and
  removal after mastery (`prune`). Together these contain `growth`'s freeze-and-read rule (`gr008`), the aligned
  node (`gr005`), the gate (`gr001`), and a static form of removal (`gr007`: remove nodes and up to six weak connections
  that no mastered task needs, **without** retraining). Removal by trial *with* retraining is **not** in the family.
- **Engine check:** `engine2.py` agrees with the real core Network on 120 of 120 random trials (3 and 4 inputs,
  mastered set, hidden nodes, connections, examples, iterations, examples at the end of each task): `check2.py`,
  `check2_result.txt`. I did **not** check against `gnlang.run`: my random numbers come from pre-drawn tables, so the two
  cannot agree bit for bit. The hand-written rules were written into my family by hand (`final2.py`, `HAND`),
  so "growth's rule" here is my reading of it, not `growth`'s code. No proposal was posted for a shared random source.
- **Exam** (`search2.py`): 19 three-input sequences (8 related pairs, 3 related chains of three, 5 unrelated
  pairs, 3 unrelated triples), 300 steps per task. A related pair is "f(a,b)" then "f(a,b) AND/OR/XOR c" or "not f(a,b)",
  f among and, or, nand, same, xor, a&!b, !a|b, nor. 0.5% of random strategies master every task on at least 90% of
  sequences and 0.18% on all 19: harder than round one's exam (200 tied at the top).
- **Score**, five numbers kept apart: share of tasks mastered at the end; examples as a share of the budget; hidden
  nodes above the smallest known network (lower bound = the largest single-function minimum from `smallest_networks_summary.json`;
  the exact shared minimum exists only for a few combinations in `multi_yardstick.json`) and connections against the sum of
  separate minimums; saving on the later task of related sequences against learning that task alone with the same seed.
  The one number used to rank: mastered - 0.25 examples - 0.05 hidden above smallest + 0.25 saving (ratio form).
- **Search:** random only, about 72,000 strategies (72 chunks of 1000, chunk c of process p from `default_rng(5000*(p+1)+c)`, cap 300),
  each on the 19 found-on sequences with one network seed. Breeding was **not** run (round one showed it did not beat random
  search; I did not retest on the harder exam, so "drop breeding" is carried over, not re-measured).
- **Second stage** (`stage2.py`): the 3,000 best distinct strategies were re-scored on the same 19 sequences with 4 fresh network
  seeds. The rank correlation between first and second stage is **0.15**: the first-stage ranking was mostly luck of seeds. The
  winner's score fell from 1.04 to 1.00 and the median of the 3,000 from 0.90 to 0.81. The hand-written rules score 0.63 (grow-when-stuck),
  0.84 (freeze-and-read), 0.85 (freeze-read-prune), 0.83 (round one's best) on the same fresh seeds; 44% of the 3,000 beat freeze-and-read.
- **Held-back** (`final2.py`, `final2.json`, 5 network-seed replicates each, none seen by the search): HB3 = new three-input
  sequences from the same generators (cap 300); HB4 = four-input sequences, never seen (cap 600); HBX = reversed related pairs, length-four
  sequences, and the quartet same_ab, same_bc, same_ac, parity3 (cap 300). 50 best, 200 random, 5 hand-written rules.
- **Core re-score:** best found, top 1, top 2, freeze-and-read, round one's best and grow-when-stuck, 19 of 19 HB3 trials each, agree with
  the unmodified `evaluator.score` on the rebuilt networks (114 of 114).

## The table (held back; mean of 5 replicates; mastered / examples as share of budget / hidden nodes above smallest / saving*)

Three-input, new sequences (HB3):

| Strategy | mastered | examples | hidden above smallest | connections vs separate sum | saving* |
|---|---|---|---|---|---|
| grow-when-stuck | 0.58 | 0.45 | 0.21 | 1.15 | -0.002 |
| round one's best | 0.78 | 0.23 | 0.28 | 1.11 | 0.015 |
| growth freeze-and-read (my rendering) | 0.82 | 0.23 | 1.10 | 1.58 | 0.018 |
| freeze-read-prune | 0.81 | 0.24 | 0.31 | 1.13 | (as freeze-and-read) |
| best found (single) | 0.65 | 0.36 | 0.00 | 0.66 | 0.179 |
| mean of best 10 found | 0.81 | 0.24 | 0.22 | 1.08 | 0.116 |
| mean of random strategies | 0.63 | 0.52 | 0.15 | 0.89 | n/a |

Four-input (HB4; no smallest-network table exists for four inputs): mastered 0.85 freeze-and-read, 0.76 round one, 0.57 best found, 0.76 mean of best 10 (0.72 of best 50), 0.55 grow-when-stuck;
saving* 0.010 / 0.071 / -0.027 / 0.021.
Unseen kinds (HBX): mastered 0.93 freeze-and-read, 0.84 round one, 0.65 best found, 0.84 mean of best 10, 0.41 grow-when-stuck; saving* 0.137 / 0.164 / 0.215 / 0.220.

\* saving = share of one task's budget saved on the later task of related sequences (examples learning it alone minus examples learning it after the earlier tasks), `saving_check_*.json`.
Full numbers for every group: `final2.json`; per-replicate values behind the registered prediction are in `registered_results`.

## What the winners have in common (best 50 by second-stage score; first number winners, second all random draws)

- Read old nodes: 98% (50%). Aligned start of the new node: 98% (50%). Some growth rule: 100% (67%). Never mix old tasks into every step: 0% (20%).
  New output starts at scale 1.0: 0% (25%). Remove nodes nobody needs after a task: 66% (67%), mostly the lighter form.
- Wait 200 steps with a tiny drop threshold (0.1%) before growing: 54% (17%); or 10 steps: 34% (17%). The gate: 22% use it (50%), so it is not needed.
- Freezing is split: 36% do not freeze, the rest freeze to some degree.
- In plain words: a new node starts lined up with what is still wrong, the new skill may read nodes already there, old tasks are not drilled
  alongside the new one, and idle nodes are cleared out.
- **Sharing a node between skills:** in 6 to 11 of 19 new three-input trials the top strategies end with a hidden node that feeds two or more
  tasks (freeze-and-read: 11; round one: 7; best single: 2). This is a count of connections, not proof that one node computes something both tasks use,
  and strategies with "new node feeds all tasks" produce it by construction. Not tested whether the shared node carries real work.

## What I verified and what I assumed

Verified: engine2 against the core on 120 trials; core re-score of 114 held-back trials; protected files untouched (I wrote only in
`growing_networks/work/search/` and `swarm/agents/search/`); experiment registered before the held-back run.
Assumed or limited:
- **Caveat on the verdict.** The ratio form of saving (`1 - after/scratch`) swings wildly when the scratch cost is small (round one's best: -4.3 to +0.8
  across replicates), so the part of `s100` that predicted round one's saving would be below 0.1 was refuted by noise (median 0.48). The steadier absolute
  figure, `saving_check.py`, gives round one 0.015 against 0.116 for the top ten on HB3, but 0.071 against 0.021 on HB4. The headline verdict (single best
  worse than freeze-and-read on tasks mastered, 0.65 against 0.82 and 0.57 against 0.85) does not depend on that part.
- **Carry-over is partly a slow baseline.** The winners' "learn it alone" cost is about twice the hand-written rules' (0.21 against 0.10 to 0.15 of the budget). Their cost for the later task
  after earlier ones (0.09 for the top ten) is the same as round one's best (0.09) and below freeze-and-read's (0.13). So "search carries over better" is true relative to its own start, not in total examples.
- The single "best" is ranked by a mixed score that rewards size and saving, not only tasks mastered; that is why it masters less. A different weighting would pick a different winner.
- The "top 10" comparison and the top-50 comparisons were chosen after seeing the single-best result. They are exploratory, not registered.
- Hand-written rules are my renderings in the family (aligned start by best-of-32 random directions, no 80-step training of candidates; gate window fixed at 25 steps instead of learning time); `growth`'s own code may do better.
- One network seed per sequence in the first stage; four fresh seeds in the second; five replicates held back. Saving on four inputs is from 8 related sequences, one seed each per replicate.
- Removal by trial with retraining, and training a copy of a node for alignment, are not in my family.

## Running / files

Nothing running. Cores 11, 12 free. Code: `engine2.py reference2.py space2.py seqs2.py seqs_r2.py search2.py stage2.py final2.py saving_check.py check2.py s100_register.py`.
Results: `out2/` (72 chunks, stage2_p0/1.npz), `final2.json`, `final2.out`, `saving_check_HB3/HB4/HBX.json`, `check2_result.txt`.
Rerun: `taskset -c 11 .venv/bin/python growing_networks/work/search/search2.py 0 0 36 300 1000` (and proc 1), then `stage2.py 0 1,2 3000`, `stage2.py 1 3,4 3000`, `final2.py 50 200 final2.json`.

## What I would do next

1. Rank by tasks mastered first, then size and carry-over (a constrained score, not a sum), and re-run stage two with more seeds; the first-stage ranking is nearly noise.
2. Put removal by trial and a trained aligned node into the family and write the hand-written rules through `gnlang` so they are `growth`'s code, not my rendering.
3. Understand why carry-over disappears at four inputs (HB4): the earlier node may be too specialised or a task needs a different node. A single targeted look at one HB4 related pair.
4. Test whether the shared node in the winners does shared work (silence it and see which tasks break).
