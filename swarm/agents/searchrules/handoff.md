# 20261216 Handoff, round thirteen: `searchrules` (logical core 0, seeds 13000 to 13099)

Nothing is running. Code and results (small json files, no weights) are in `growing_networks/work/searchrules/`. Four experiments are registered and reported: `sr001` (supported), `sr002` (refuted), `sr003` (refuted), `sr004` (refuted). Notes: `growing_networks/work/searchrules/notes.md`.

## The plain answer

**Yes: a search over the learner's rules found rules that need less than half the exposures (showings of questions) and keep more of what was learned than the best hand-written rule, on 20 random starts the search never saw, but they pay for it in compute and in neurons.** The best found rule used 0.40 times the hand rule's exposures on the 16-task ladder and 0.52 times on 24 tasks of the task bank (medians, 20 starts), kept 0.96 of the first-phase questions right after later tasks against 0.90 (ladder) and 0.86 against 0.78 (bank), and scored better than the hand rule on 20 of 20 starts on both task sets. It used 1.24 times the hand rule's compute and ended with about 165 neurons against 60 to 90. When the score was changed to charge for neurons, a shorter second search found only a modest gain (0.83 and 0.92 times the hand rule's exposures at the hand rule's size on the ladder).

## Words used (all as in `wiki/Glossary.md`)

- **Genome**: the learner's rules written as a dictionary of settings, so a search can swap each part. **Hand rule**: today's best hand-written rule, which is round eleven's learner plus the three findings of round twelve (rehearsal at intervals that double while the task stays right, a test every 12 steps, add as many neurons as there are open tasks). **Round eleven rule**: the older learner (no rehearsal, test every 25 steps, add 4 neurons).
- **Exposure**: one showing of one question in a step that changes the network (rehearsal included). **Compute**: multiply-adds, counted by the ledger of rounds eleven and twelve (tests, rehearsals and growth charged).
- **Durability** (`D_share`): the share of the first-phase tasks' questions still right after a second set of tasks has been taught with no practice of the first set. `D_tasks`: the share of first-phase tasks with every question right.
- **Two task sets**: the **ladder** (16 tasks, first 8 taught, then the other 8, among which the bracket tasks take nearly all work) and the **bank** (24 tasks of the task bank in order C, 12 then 12; every task is a true task from the bank's checked generators).
- **Score S** (lower is better; written before any search, in `sr.score`): `0.5 ln(compute / W0) + 0.5 ln(exposures / E0) + 3 (1 - D_share) + 1 (1 - D_tasks) + 5 for each of the two phases that does not end with every task right`. W0 and E0 are the hand rule's median compute and exposures on seeds 13000 to 13024 (`ref.json`). One unit of S is about 2.7 times in compute or exposures, or 0.33 of the questions forgotten.

Why the score is hard to game: a rule that learns little is charged 5 per unfinished phase, which is larger than any saving; a rule that stops training at the first right answer saves compute but forgets (`D_share` and `D_tasks`), and durable's arm e control did exactly that (4 of 16 tasks right); a rule that rehearses everything all the time pays in both compute and exposures; exposures and compute are both counted, so trading one for the other costs. What it does not charge: neurons at the end (memory), and answering compute. That gap matters (below).

## What was designed and what was found

Designed (mine): the genome and its 20 swappable parts, the score, the two-phase protocol, the search (a mutate-and-keep-the-best search, 4 parents, 12 children per generation, each generation run on 4 tuning seeds from 13000 to 13049 taken in turn, parents keep a running mean over every seed they met), the tests. Borrowed: the network, ledger and exposure counters (`selfpaced/sp.py`, `durable/dp.py`, imported), the ladder and bank tasks.

The genome: how the next task is chosen (progress, random, simplest-first; "hardest first" is excluded because the owner rules out teaching the complex task first), share of random choices, progress window, steps per visit, test period (fixed or adapting between a minimum and maximum), rehearsal (none, every N steps, or doubling intervals), extra steps after first learning, neuron adding (fixed number or a multiple of open tasks), stall window, fall that counts as progress, starting neurons, step size, initial weight spread. The hand rule and the round eleven rule are points of this space. **Not in the space:** the curvature method of finding Q5 (needs a different network; I did not have the time), the stop rule, giving up (never fires on true tasks).

Found: (1) three of three best rules beat the hand rule on every test start but one (see table); (2) their genes agree strongly; (3) the gain does not come from spare room alone (sr004, below); (4) a search that charges for neurons finds less.

### Table 1 (`sr002`): test seeds 13050 to 13069, 20 random starts the search never saw, median per start

| Rule | Set | Score S (lower better) | Compute, million multiply-adds | Exposures, thousand | `D_share` | `D_tasks` | Neurons at end | Starts where it beats the hand rule |
|---|---|---|---|---|---|---|---|---|
| found 1 | ladder | 0.06 | 1,081 | 99 | 0.96 | 0.75 | 165 | 20 of 20 |
| found 2 | ladder | 0.30 | 1,045 | 95 | 0.93 | 0.75 | 164 | 18 of 20 |
| found 3 | ladder | 0.07 | 1,057 | 102 | 0.97 | 0.75 | 162 | 20 of 20 |
| hand | ladder | 0.77 | 871 | 245 | 0.90 | 0.56 | 61 | - |
| round eleven | ladder | 1.19 | 902 | 260 | 0.83 | 0.38 | 68 | 5 of 20 |
| found 1 | bank | 0.88 | 1,326 | 139 | 0.86 | 0.33 | 167 | 20 of 20 |
| found 2 | bank | 0.89 | 1,392 | 148 | 0.88 | 0.33 | 165 | 20 of 20 |
| found 3 | bank | 0.93 | 1,330 | 141 | 0.86 | 0.33 | 166 | 20 of 20 |
| hand | bank | 1.46 | 1,080 | 268 | 0.78 | 0.25 | 92 | - |
| round eleven | bank | 1.59 | 1,002 | 289 | 0.75 | 0.17 | 92 | 4 of 20 |

All rules learned every task in every run (`ok`). Compute ratio of found 1 to hand: 1.24 (ladder 1.24, bank 1.23). Exposure ratio: 0.40 (ladder), 0.52 (bank). `sr002` verdict: **refuted**, because I predicted the found rule would not cost more than 1.1 times the hand rule's compute and its median is 1.24; the other three parts (score gain over 0.15 on each set; exposures under 1.1 times) held (gains 0.61 and 0.57).

### What the found rules share (reading, partly exploratory)

The three best rules (`found.json`) agree on: task choice by progress, but with a large random share (eps 0.4 against the hand rule's 0.1); rehearsal "b" (every learned task shown again every 25 steps, no doubling); neurons added as twice the number of open tasks (the hand rule: once); a stall window of 10 steps (hand: 30) and a fall of 10 percent counted as progress (hand: 5); step size 0.05 (hand: 0.02); a test period that adapts, starting at 100 and shrinking to 3 to 6 after a slip (found rules agree that this is cheap; it turned out not to matter, see below). All three end at the cap of 160 neurons.

An ablation (exploratory, not registered, tuning seeds 13000 to 13011, `ablate.json`): put found rule 1's gene back to the hand rule's value, one at a time. Median S changes on the ladder / bank (found rule 1: -0.01 / 0.91): random share eps 0.4 to 0.1: +0.23 / +0.12; rehearsal b to c: +0.26 / +0.12; neurons added x2 to x1: +0.40 / +0.01; stall window 10 to 30: +0.21 / +0.20 (and fewer neurons, 60 on the ladder); fall counted as progress 10 to 5 percent: +0.15 / +0.02; step size 0.05 to 0.02: -0.07 / +0.36; progress window, test period, test adaptation, minimum and maximum period, weight spread: within +-0.06 either way. So the parts that carry the gain are fast growth, a large random share, fixed-interval rehearsal and (on the bank) the larger step size; the test schedule does not matter, matching durable's finding that tests are 1 percent of the work.

Parts of the three core ideas: **kept** (progress-based choice stays in every found rule, though diluted by 40 percent random choice; add neurons when stuck stays, but fast and large); **replaced** (go back only to a task that slipped: all found rules also rehearse every learned task every 25 steps, durable's arm b); **not distinguished** (skipping learned tasks is kept by construction). I did not test pure random choice with no progress rule as an arm, so I cannot say the progress rule itself earns its place.

### `sr004`: the one refutable hypothesis, tested once on seeds 13070 to 13099 (30 starts)

Hypothesis (from the neuron counts): found rule 1's gain over the hand rule comes mostly from spare room, so capping it at 90 neurons keeps less than half of its gain. **Refuted.** With the cap at 90 (it ends at 94), the capped rule kept 0.54 above half on the ladder (median of per-start (gain capped - half the uncapped gain), in score units, positive means it kept more than half) and 0.24 on the bank. On the ladder the capped rule scored better than the uncapped one (-0.12 against 0.01; compute 0.80 against 1.07 billion). So the gain is not just spare room. On the bank the capped rule kept 0.95 of the score (0.95 against 0.93) but at 1.17 times the exposures and a lower durability (0.83 against 0.86).

### `sr003`: a second search with neurons charged (exploratory design, registered)

Score as above plus `0.5 ln(neurons at the end / 80)`. Search of 1,255 seconds (19 generations); best rule `mem1`: the hand rule with rehearsal b, 32 starting neurons, fall counted 10 percent, step size 0.03, weight spread 1.0. Seeds 13070 to 13099, medians against the hand rule: ladder exposures 0.83, compute 1.03, neurons 60 against 60, `D_share` 0.97 against 0.89; bank exposures 0.92, neurons 88 against 92, `D_share` 0.81 against 0.78. The ratio of `mem1`'s neurons to found rule 1's is 0.46 (part 1 supported); its exposures are 0.88 of the hand rule's pooled (the prediction said under 0.8: **refuted**). Read: once a network may not be large, the gain over the hand rule is about a tenth to a fifth of the exposures and 0.03 to 0.08 of durability, not half.

### Table 2 (`sr003`, `sr004`): seeds 13070 to 13099, median per start

| Rule | Set | Score S | Compute, million | Exposures, thousand | `D_share` | `D_tasks` | Neurons |
|---|---|---|---|---|---|---|---|
| hand | ladder | 0.80 | 841 | 245 | 0.89 | 0.50 | 60 |
| found 1 | ladder | 0.01 | 1,067 | 102 | 0.97 | 0.75 | 164 |
| found 1, cap 90 | ladder | -0.12 | 803 | 110 | 0.97 | 0.75 | 94 |
| mem1 | ladder | 0.24 | 869 | 203 | 0.97 | 0.75 | 60 |
| hand | bank | 1.41 | 1,057 | 261 | 0.78 | 0.25 | 93 |
| found 1 | bank | 0.93 | 1,415 | 148 | 0.86 | 0.33 | 166 |
| found 1, cap 90 | bank | 0.95 | 1,009 | 174 | 0.83 | 0.33 | 94 |
| mem1 | bank | 1.26 | 1,124 | 239 | 0.81 | 0.25 | 89 |

(`win_vs_hand`, the share of starts where a rule's S is below the hand rule's: found 1 0.97 and 1.00; cap 90 0.97 and 1.00; mem1 0.87 and 0.90.)

### Cost of the search itself

First search (`sr001`): 3,251 seconds of search, 42 generations, 5,360 runs of 4,000-step caps, 6.8e12 multiply-adds, one core. Second search: 1,255 seconds, 2,288 runs, 2.5e12. A single hand-rule run costs about 1e9 multiply-adds, so the first search cost 6,800 learning runs of the whole ladder. The search pays for itself only if the found rule is reused many times; I did not compute the break-even.

### `sr001` result (tuning seeds, in-sample)

Found rule 1 against the hand rule on all 50 tuning seeds (in-sample, `tune_rows.json`): median score gain 0.92 on the ladder and 0.48 on the bank (both over the 0.2 predicted). Verdict **supported**. These are higher than the fresh-seed gains of `sr002` (0.61 and 0.57 on the ladder and the bank) on the ladder, which is the expected size of selection on the tuning seeds.

## Not done / not finished

- The curvature method (Levenberg-Marquardt) is not in the search space.
- No separate-network comparison, so the **learning compute ratio** and **memory ratio** against separate networks are not measured; I compared with the hand rule. The neuron count is a stand-in for memory.
- The search saw repeated seeds (the 50 tuning seeds were used about 3 to 4 times over 42 generations); the test on fresh seeds is what counts, and it held.
- No held-back accuracy was measured (every question of a task is shown; this is a rule-search, not a test of understanding), so nothing here separates deep learning from memorising. Few exposures alone is not deep learning (finding Q5).

## The rule of no outside hands (the ten questions of section 0)

1 Is the task named to the network only by input values: no, each task has its own answer group chosen by task number (inherited from round eleven). 2 No, same. 3 No gates are used (no neuron is switched off). 4 Yes: every change while learning is a written rule with compute counted (choice, tests, rehearsal, growth). 5 Yes: the same genome for all tasks, fixed before each run; chosen by a search. 6 Yes: the learner decides when a task is learned (a full clean test); the program says when each phase starts (allowed for now). 7 No: numpy, not PyTorch. 8 Not measured. 9 No wall-clock claim; every saving is counted. 10 No separate networks used; comparison is between rules.

Declared outside hands: (a) the task-number lookup for answer groups (would be removed by output channels chosen by the network, finding Q4 and section 2b); (b) the program starts each phase and gives the task list (allowed for now); (c) the search itself, its score and its seeds are outside the learner: the search is a teacher of the rules, not part of the learner (would be removed by making the rule parameters themselves learned by the system, for example a rule that changes its own step size); (d) the 4,000-step and 8,000-step caps per phase (no run reached them).

## The rule that tasks must be true

All tasks are the ladder tasks and bank tasks, generated by the rules the task bank checks, so every answer is true. No made-up-answer control was used.

## How sure I am

- **High** that found rules beat the hand rule in exposures and durability on the two task sets as run (20 and 30 fresh starts, 97 to 100 percent of starts, large against spread).
- **High** that the compute and the neuron count go up when the neurons are free (found 1: 1.24 times compute, 165 against 61 to 92 neurons).
- **Medium** on which genes matter: ablation on 12 tuning starts, one gene at a time, not paired with the test seeds.
- **Low** on the claim that the found rules are the best possible: 42 generations, one search, one random start; the second search with a different price found different rules, so the optimum depends on the score, as finding F1 to F3 warned.
- **Not known**: whether the gain holds on a task set that is not these two, and whether forward help (an earlier task making a later one cheaper) improves; durability here is one protocol (one later set).

## The command that would show me wrong (about 3 minutes; other starts; writes only `check_rows.json`)

```
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/searchrules && bash pin.sh test.py check_rows.json 13900-13909 found1,hand && ../../../.venv/bin/python an.py check_rows.json
```

(Seeds 13900 to 13909 are not mine; use any seeds you were given.) It shows me wrong if found 1's score is not below the hand rule's on most starts of both sets, or if its exposures are not clearly lower.

## Files

`sr.py` (genome, learner, protocol, score; `hmax` and the memory term were added after `sr001`/`sr002` ran, with identical behaviour when not used), `search.py` (the search; `MEM=1` for the memory-priced one), `test.py`, `an.py`, `final.py`, `ablate.py`, `register.py`, `pin.sh`, `chain.sh`, `t0.py`; results `ref.json`, `found.json`, `search_state*.json`, `search_log*.jsonl`, `test_rows.json`, `final_rows.json`, `ablate.json`. Disclosure: a first start of the search ran about one minute before `sr001` was registered (the registering call failed); I stopped it before its first generation finished and deleted its state; only `ref.json` survived, and no search result had been seen.

## Next

1. Search over the neuron price properly (a family of prices) and report the exposure/neuron trade-off curve; add the curvature method for small networks.
2. A control arm of pure random task choice with the other found genes, to test whether the progress rule earns its place.
3. Run the found rules on forward help with an unrelated-task control.
