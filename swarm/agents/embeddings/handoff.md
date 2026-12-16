# 20261216 Handoff, agent `embeddings`, round thirteen

Written for a reader who was not there. Code and data are in `growing_networks/work/embeddings/`. Nothing is running. No weight files were written. Times are from the machine clock (about 02:12 to 03:30 UTC).

## 1. The plain answer

**Yes for the order of numbers, no for the rest.** In one network taught 37 task-bank tasks simple-first, the vectors of the whole numbers 0 to 7 came to lie in order of value (a rank correlation of 0.55 between how far apart two numbers are and how far apart their vectors are, against 0.0 for untaught vectors; 10 of 10 starts, repeated on 20 new starts), and they did so only where the tasks taught needed order. But the vectors of different symbols with the same meaning (`true` and `on`) did not end alike, and **how alike two tasks' instruction vectors are did not predict which tasks help which: it correlated slightly the wrong way** (rank correlation -0.13 on 10 starts and -0.16 on 20 more, against the +0.15 I predicted). Rules that shape the space (sharing the answer vectors with the input vectors) raised held-back accuracy by about 6 points but did not cut the showings needed; the shared network still needs about twice the showings of separate networks.

## 2. What was designed and what was found

**Designed** (code `emb.py`). One network with: a learned vector (8 numbers, or growing from 2) for every input symbol (`true`/`false` for logic bits, `on`/`off` for counting switches, one per whole number); a learned vector for every word of the task's written sentence (`Spec.doc` of the task bank), the instruction vector being the mean of its words; one hidden layer of `tanh` neurons that reads the slot vectors and the instruction vector (the instruction is added to each neuron's input, there are no switches); one answer neuron per answer symbol (arm "untied"), or the answer symbol's vector is the same vector as the input symbol of that value (arm "tied"). Learner rules, all inside the loop and all counted: tests every 5 steps; a task is learned when every shown question is right and every earlier task is still right; up to 4 earlier tasks that slipped are practised with the new task; when the loss has not fallen to 0.9 of its value 20 steps ago, 4 neurons are added (arm `grow_d`: on every second such stall, one number is added to every vector instead, up to 8; new numbers start small and the weights reading them start at 0). 37 tasks in a fixed order, simple first: logic on 1 to 4 bits, counting switches, counting on, comparing numbers, arithmetic, three-number tasks. Tasks with 24 or more questions show only 70% of their questions; the rest are held back.

**Measures of the space** (defined and tested on constructed cases, emb001): *order score* = rank correlation between |i - j| and the distance between the vectors of numbers i and j, over all pairs of the numbers 0 to 7 (1.0 for vectors built in order; random vectors score 0.00 with spread 0.19 per start, so one start needs about 0.4 to be believed; I use medians over 10 or 20 starts). *Pair percentile* = the share of all pairs of vectors that are less alike (cosine) than a named pair (a copy scores 0.99; a random pair 0.51 with spread 0.28 per start, so only medians over starts mean anything).

**Found**, with every number a median over starts unless said. "Showings" = for each task, the number of training steps times the number of shown questions, summed over the 37 tasks (each step shows each shown question of the task once; showings of practised older tasks are not counted here). All 8 learned arms learned all 37 tasks on every start.

### Table A. The curriculum arms (emb002, emb004, emb005; 10 starts, seeds 13300-13309; replication emb006 on 20 starts, 13320-13339)

| Arm (what differs) | Order score of numbers 0 to 7 (1 = in order, 0 = no order) | Held-back accuracy, as points above the share of the commonest answer (higher is better) | Showings summed over 37 tasks (lower is better) |
|---|---|---|---|
| base: untied, vectors of 8 numbers | 0.55 (rep. 0.53) | +7.1 (rep. +7.4) | 82,512 (rep. 80,488) |
| d2: vectors of only 2 numbers | 0.49 | +1.8 | 88,955 |
| grow_d: start at 2, grow to 8 when stalled | 0.50 | +6.8 | 82,232 |
| tied: answer vector = input vector | 0.64 (rep. 0.65) | +13.7 (rep. +13.4) | 74,392 (rep. 77,735) |
| grow_tied | 0.62 | +12.4 | 81,052 |
| frozen: vectors never learned (control) | -0.02 (rep. -0.03) | +5.3 | 80,630 |
| decay: cost pulling vectors to zero | 0.25 | +3.7 | 103,542 |
| pull: **outside hand**, neighbouring numbers pulled together | 0.83 (rep. 0.86) | +13.4 (rep. +14.5) | 97,085 (rep. 90,018) |
| separate networks, one per task (comparison) | not applicable | not computed | 39,638 (rep. 42,245) |

The commonest-answer share in held-back questions is 43% on average, and held-back accuracy of base is 52% (tied 57%). That is better than guessing the commonest answer but poor: most of the three-number tasks (`addsub` 29%, `mul_add` 26%, `sub3` 32%) stay near guessing.

Paired counts on the 20 new starts (same start, two arms): tied beats base on held-back accuracy on 16 of 20 starts, on order score on 17 of 20, but on showings on 10 of 20 (no difference). Learned beats frozen on order score on 20 of 20; on showings learned is lower on only 12 of 20 (no difference: learned vectors do not speed learning here). The declared pull gives the highest order score on 20 of 20 starts but needs more showings on 19 of 20. Check on 5 fresh starts (13380-13384, `check.sh`): base 0.55, tied 0.64, frozen -0.20 order score; held-back +7.9 and +11.6 points: same picture.

### Table B. Shared network against separate networks (emb005, 10 starts; replication 20 starts)

| Ratio of the one shared network (arm base) to 37 separate networks given the same learning rule | Result (replication) | Good or bad? |
|---|---|---|
| Exposure ratio: showings of the new task's questions | 2.10 (1.90) | Bad: the shared network needs about twice the showings |
| Learning compute ratio: multiply-adds of training counted by formula | 154 (145) | Very bad: the shared network has 256 neurons all computed for every batch plus practice of older tasks; a separate network has about 10 |
| Seconds ratio: process seconds of training | 9.3 (8.7) | Bad |
| Memory ratio: numbers kept | 1.59 (1.6) | Bad (below 1 would be good); tied is 1.27 |

The shared network reached the 256-neuron cap in every arm and every start, so capacity may be what limits it. I did not test a larger cap. So conviction 1 (shared neurons learn faster with fewer neurons) is "not yet" in this design; what is in the way: the instruction only adds to each neuron's input so every task disturbs every neuron (about 2,200 to 3,000 slips of older tasks per run), and the cap.

### Table C. How the space grows (emb002 trace; median over 10 starts; order score of numbers 0 to 7 after k tasks)

| Tasks taught so far (last task) | 16 (count4) | 20 (minus_one) | 24 (n_max) | 28 (abs_diff) | 36 (max3) |
|---|---|---|---|---|---|
| base | -0.02 | 0.37 | 0.50 | 0.59 | 0.56 |
| tied | 0.07 | 0.55 | 0.59 | 0.63 | 0.62 |
| pull (outside hand) | -0.37 | 0.91 | 0.92 | 0.91 | 0.84 |
| frozen | -0.02 | -0.02 | -0.02 | -0.02 | -0.02 |

The order appears when the number tasks begin (tasks 17 to 20) and then settles. In arm grow_d the vector length went 3, 5, 6, 7, 8 by task 20 (grown when learning stalled, mostly on the first number tasks).

### Table D. Does order appear only where the tasks need it? (emb008, 20 starts, seeds 13360-13379; the network taught only these number tasks)

| Tasks taught | Median order score of numbers 0 to 7 (range) |
|---|---|
| none (random vectors) | -0.04 (-0.19 to 0.22) |
| only "are the two numbers the same" (needs no order) | 0.04 (-0.19 to 0.36) |
| only "is the first smaller" | 0.76 (0.37 to 0.85) |
| "smaller", "bigger", "compare" | 0.52 (0.23 to 0.75) |
| "same", then "smaller" | 0.33 (-0.25 to 0.63) |

This repeats finding K2 on a different network: the number vectors take an order only where the task needs order. Teaching "same" first lowered the later order score from 0.76 to 0.33.

### Table E. Does the closeness of instruction vectors predict which task helps which? (emb003 on 10 starts, seeds 13310-13319; emb007 on 20 starts, 13340-13359)

Design. 20 tasks, all 380 ordered pairs (A, B). For each start: showings to learn B from a fresh network, and showings to learn B after learning A alone (A then practised if it slips). Help = the first minus the second. **Excess help** = help minus the mean help from the unrelated tasks (no "builds on" in either direction anywhere in the task bank's chain, and a different bank skill), so that spare room cannot pass as knowledge (finding Q7). Only 14 of the 380 pairs have a bank "builds on" edge.

| Feature of the pair (A, B), measured before B is learned | Rank correlation with excess help, median over starts (10 starts; 20 new starts) | Reads as |
|---|---|---|
| cosine of the two instruction vectors, after A | -0.13 (-0.16), every start between -0.27 and 0.00 | alike instructions help less, if anything |
| share of words in common (no network) | -0.20 (-0.19) | same |
| share of input and answer symbols in common (no network) | -0.39 (-0.39) | strongest, and negative |
| the bank says B builds on A | +0.04 (+0.05) | essentially none |

Why negative: pairs that share symbols but give different answers to the same inputs (`n_equal` then `n_less`, `abs_diff` then `n_add`) cost 50 to 70 more showings; learning any unrelated task first cost about 8 extra showings on average (practice of A competes with B). The 14 "builds on" pairs did gain: +1.9 (first 10 starts) and +4.9 (new 20) showings against -2.0 and -1.8 for other pairs, with large gains for `n_sub` then `abs_diff` (about 37 showings saved), `or3` then `or4` (22 to 25), `and3` then `and4` (20). The instruction cosine does separate "builds on" pairs from the other pairs (probability that a builds-on pair has a higher cosine than another pair: 0.89), but plain word overlap does so better (0.95). So **the space reflects how the tasks are written, not what helps learning**. This matches finding Q7 (the world-model score did not predict help).

## 3. Verdicts of the registered experiments

| Id | What | Verdict (computed by the judge from the prediction written first) |
|---|---|---|
| emb001 | measures on constructed cases | supported (registered after its first run; I said so in the record) |
| emb002 | space forms: order above 0.4 (yes, 0.55), true~on alike above 0.75 (no: 0.48, against 0.26 for the control true~off) | refuted: half right |
| emb003 | cosine predicts excess help (above +0.15): got -0.13; and below word overlap | refuted |
| emb004 | tied raises order (yes) and held-back accuracy (yes); grow_d fewer showings than d2 (yes); learned fewer showings than frozen (no: 82,512 against 80,630) | refuted: three of four parts right |
| emb005 | shared network above 1.5 times the showings (yes) and compute (yes), fewer numbers than separate (no: 1.59) | refuted: memory part wrong |
| emb006 | replication on 20 new starts of tied held-back, learned order, exposure ratio | supported |
| emb007 | replication of the negative correlation on 20 new starts | supported |
| emb008 | order only where tasks need order | supported |

## 4. The rule of no outside hands: the ten questions, and declared outside hands

1. Task named to the network only by values on its input neurons: **yes** (the words of the written sentence, through learned vectors; no number or name).
2. Answer neurons chosen by the network's own connections: **no**. For each task, the code passes the set of answer symbols that task can have (`ansym`) and only those neurons compete. Outside hand; what would remove it: the output channel scheme of section 2b (agent `channels`).
3. Switched-off neurons switched off by a connection: **not applicable**: there are no switches in this network.
4. Every change while learning is a written rule that runs by itself, with compute counted: **yes** (neuron growth, vector growth, practice of slipped tasks); the compute of the periodic tests is counted. The tasks arrive in a fixed simple-first order given by me: outside hand (the "teacher"; ruled allowed for now; the round-eleven rule that chooses the next task could replace it).
5. Settings the same for all tasks and fixed before the run: **yes**.
6. The learner decides itself when a task is learned: **yes**, with the rule "every shown question right and every earlier task still right"; this reads the answers of the questions, as the teacher does.
7. Ordinary framework code with automatic gradients: **yes** (PyTorch). Saved and loaded with standard tools: **not done** in this round.
8. After loading, answers with nothing attached but question and instruction: **not tested** (the save and load was not done); the code path itself answers from the question symbols and the instruction words only.
9. Every claimed saving shown in seconds by running code: I claim no saving; the seconds ratio of Table B is measured as process time.
10. Separate networks given the same rules: **yes** (same learning rule and growth; no instruction; only the symbols and answer symbols of their own task, which the code picks: a person-picked input set, declared).

Other outside hands declared: (a) the arm `pull` (neighbouring numbers pulled together) knows which symbols are neighbouring numbers; it is a reference point only, and arm `tied` plus tasks that need order is the version without it. (b) The symbol alphabet is given: which values are `true`/`false`, `on`/`off`, or numbers is set by the code from the task bank's skill, not found by the network; this is the reason `true` and `on` could be expected to be alike but were never forced to be. (c) The word list and the splitting of a sentence into words.

## 5. The rule that tasks must be true

All 37 tasks come from the task bank, whose answers are computed by its own rules and checked by a second independent rule (`bank.py`). Nothing was made up, shuffled or random. Held-back questions are true questions of the same tasks.

## 6. How sure I am

- Order of number vectors where order is needed: **solid** (10 starts, 20 new starts, 5 fresh starts, 20 starts on a smaller curriculum; the control with frozen vectors scores 0).
- Tied vectors raise held-back accuracy by about 6 points: **fair**: three sets of starts agree (10, 20, 5), but the absolute held-back accuracy is only 57%, and it is measured on 10 tasks only.
- Instruction-vector closeness does not predict help: **fair to solid** for this network (30 starts, all negative), but the instruction vector is a mean of word vectors from about 37 sentences; a richer space might behave differently, and the set has only 14 builds-on pairs.
- Shared network at about twice the separate networks' showings: **fair**, but capacity-capped (256 neurons) and the tuning was light (12 settings on two tuning seeds, not the experiment seeds); a gated version (idea in the idea log) might close it.
- Not covered: the "and~or" and "bigger~smaller" word pairs gave no result I would trust (median percentiles 0.85 and 0.45 in base, 0.72 and 0.41 with frozen random vectors; the spread is 0.28 per start). No test of whether pictures or beeps get vectors (grid and beep tasks were left out). No test of the learned space on tasks never taught. No save-and-load.

## 7. The command that would most quickly show me wrong

```
bash growing_networks/work/embeddings/check.sh 13385-13389
```
About 3 minutes on core 3. It runs arms base, tied and frozen on 5 starts nobody used, writes only to the scratch folder and deletes it, and prints the order score and held-back accuracy. I am wrong about the order result if frozen scores 0.3 or more, or base scores under 0.3; I am wrong about tied if its held-back accuracy above the commonest answer is not above base's.

## 8. Reading and ideas

Half a page on what the literature suggests is in `swarm/agents/embeddings/reading.md` (seven sources, abstracts opened; the book *A Thousand Brains* was not read, only the technical paper's abstract). The ideas I would try next are in the idea log (i391 onward): predict help from answer agreement on shared inputs rather than instruction closeness; compare the number spaces of two differently started networks by their distance tables; train vectors whose every prefix is usable (Matryoshka) so growth needs no relearning; a ring-shaped measure for remainder tasks; gating the neurons by the instruction instead of adding it; an inside-the-system replacement for the hand pull; and the effect of the order of teaching ("same" before "smaller" halves the later order score).
