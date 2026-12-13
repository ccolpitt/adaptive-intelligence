# Handoff: `decide`, round eight

Started 17:53 UTC, written 19:45 UTC on 2026-12-13. Logical core 0 only. Nothing is running. Code, caches and logs are in `growing_networks/work/decide/` (no weight files). Per-seed rows are in `growing_networks/work/decide/cache/rows_main_<family>_<tasks>.json`; the full table is `growing_networks/work/decide/table_main.txt`.

## The plain answer

**No single choosing rule stayed at or below separate networks on nested tasks, unrelated tasks and a mix of both.** A learner that always takes fresh, protected neurons stays at 0.6 to 0.8 times tuned separate networks on every family and every number of tasks (2 to 16), but it never reuses, and on an eight-task chain of truly nested tasks it costs 1.9 times separate networks. A learner that may instead read the frozen answer neurons of earlier tasks costs 0.18 times separate networks on that chain (10 of 10 runs below 1), but the same rule costs 1.2 to 1.5 times separate networks, and about 2 times the fresh-only learner, on different operations and mixed tasks, because a short trial cannot tell nested tasks from unrelated ones. What was designed: the learner, its ledger and the choosing rules. What was found: reading old answers pays hugely on the chain and nowhere else; freezing beat lessons everywhere; the trial does not choose well.

## What was built

All code is mine, in `growing_networks/work/decide/` (`dl.py` the learner, `dh.py` families and baselines, `run_main.py` the runner, `agg.py` the table, `report.py` and `report6.py` the registered results). Task families are those of `unrelated` (imported, not changed), plus a chain of eight nested tasks (`a_chain` of `unrelated`: task k is the sum modulo 3 of the first k+2 three-valued slots, so each task contains the previous one) and extra number-relation, logic and bracket tasks to reach 16 tasks.

- **The network** is a list of blocks of tanh neurons. A block is added for one task. Its neurons read the task's own input columns (those not constant on the task's questions) and, if chosen, the outputs of whole earlier blocks. Each task has a private **answer block** (its answer neurons: one per answer value) that later tasks may read, which is what lets a nested task build on an earlier answer.
- **Protecting** old tasks means freezing the incoming weights of every old block. Old tasks then stay exactly right with no lessons; I checked at the end of every run that all tasks are fully right.
- **Compute** counts multiplications as in round seven: a training step on q questions costs 3 times the connections times q, a test costs the connections times q, and failed attempts, trials, and growth all count. One addition: frozen old neurons are run once per stage and their outputs kept (cached), and that one pass is charged. The table column "no-cache" instead charges the old neurons' forward pass at every step and test; it is the stricter figure.
- **Growth rule**: a new block starts with 16 neurons (or none when only reading old answers). Every 25 steps the learner tests; if the loss fell by less than 10 percent over the last 25 steps and the task is not yet right, it adds max(4, half the current number) neurons. At most 4,000 steps per task.
- **Short warm-up**: the first 10 steps of each task are trained on 32 questions only (the trial; the winner's numbers carry over). This is a trick I found, not designed: separate fresh networks with it cost 0.6 to 0.7 of the same networks without it (tuning seeds). The separate baselines S1 and S7 do not get it, so I also report the fresh-only learner with it (`fresh_w`) as the control for what choosing adds.
- **Baselines**: **S1** = one separate network of one hidden layer per task, same code and ledger, size (4 to 64 neurons) and step size (0.03 or 0.1) tuned per task on seeds 100 to 103, only the final run charged (the round-seven method). **S7** = round seven's tuned two-layer separate networks (only where round seven tuned them). Ratios are learner compute divided by baseline compute for the same seed, median over seeds 200 to 209 (5 seeds at 16 tasks and where marked). Tuning seeds were 100 to 103 (100 to 102 for the rule settings).

## The learners (rules)

| Name | What it does |
|---|---|
| `shared` | Round seven's share-everything learner (weights open, lessons), re-run in this code on the same seeds; reproduces round seven's table exactly (nested 0.83, operations 4.72, 13.21, 49.03 against S7). |
| `fresh_w` | Separate everything: a fresh protected block per task, grown by the rule above, with the warm-up. |
| `a` | Always read everything old (hidden and answer neurons), frozen, start with no new neurons, add as needed. |
| `a2` | The same, but read only old answer neurons. |
| `b` (registered) | Short trial of each option (fresh 16 neurons; read old answers with 16 new; read everything with 16 new), 10 steps on 32 questions, judged by log loss fall per unit of work, winner continues. |
| `bcap` | `b`, but reuse is chosen only when its trial is 1.5 times better, and a reuse attempt is dropped after 400 steps (then fresh neurons). Added after `b` failed on 4 of 10 mixed-8 runs, where the trial picked reuse on a parity task and got stuck. |
| `b0` | `bcap` with a cheaper reuse option: read old answers with no new neurons at first. Added after `b` never reused on the chain; the option and settings were chosen on tuning seeds 100 to 102. |
| `c` | Start with old weights open and lessons on slipped old tasks; when old tasks are found wrong at 2 tests, restore, and take fresh protected neurons. |
| `open` | Always read everything old, weights open, lessons on slipped old tasks, never switch (lessons instead of freezing). |

## Table: median ratio against S1 (separate networks tuned in this code), by learner, family and number of tasks

"x/y right" is the number of runs in which every task was learned. A ratio computed with a run that failed counts its capped cost. 5-seed cells are marked *.

| Family | Tasks | shared | fresh_w | b | bcap | b0 | a2 | open |
|---|---|---|---|---|---|---|---|---|
| different operations, same two numbers | 2 | 3.26 | 0.61 | 0.71 | 0.71 | not run | 1.67 | 2.35 |
| | 4 | 7.61 | 0.68 | 0.94 | 0.94 | 0.92 | 1.45 | 4.76 |
| | 8 | 18.2 | 0.67 | 1.19 | 1.19 | 1.17 | 2.66 | 56 |
| | 16 | 68.9 | 0.73 | 1.79 | 1.79 | 0.99* | 1.58* | not run |
| nested (B1..B4; chain for 8) | 2 | 1.52 | 0.79 | 0.80 | 0.80 | 0.59 | 0.58 | 2.97 |
| | 4 | 1.36 | 0.67 | 0.68 | 0.68 | 0.95 | 2.70 (9/10 right) | 72 (0/10 right) |
| | 8 (chain) | not tuned | **1.91** | 1.56* | 1.86* | **0.18** (10/10 right, no-cache 0.50) | **0.18** (no-cache 0.48) | 55* (0/5 right); `c` 2.79* |
| mixed (B1..B4 among number relations and logic) | 4 | 26.3 | 0.84 | 0.89 | 0.89 | 2.03 | 88 (5/10 right) | 311 (0/10 right) |
| | 8 | 54.0 | 0.75 | 1.16 (6/10 right) | 0.87 | 1.45 | 43 (0/10 right) | 69 (0/10 right) |
| | 16 | not tuned | 0.65 | 0.85 (6/10 right) | 0.72 | 0.93* | 6.9* | not run |
| number relations and logic only | 4 | not run | 0.61 | 15.8 (5/10 right) | 0.92 | not run | 140 | not run |
| | 8 | not run | 0.63 | 1.41 (8/10 right) | 1.11 | not run | 211 | not run |
| | 16 | not run | 0.65* | 1.19* | 1.19* | not run | not run | not run |

Against round seven's separate networks (S7), where tuned: `fresh_w` is 0.44 (2 operations), 0.51 (4), 0.46 (8), 0.49 (16); nested 0.41 (2), 0.37 (4); mixed 0.44 (4), 0.55 (8). `shared` is 0.64 and 0.83 on nested 2 and 4 and 2.3, 4.7, 13.2, 49.0 on operations 2, 4, 8, 16. S7 itself costs 1.4 to 1.9 times S1 (it uses a wider two-layer network), so S1 is the stricter yardstick.

All tasks were right on all runs for `fresh_w`, `shared` and S1 everywhere in the table. Only the cells marked have failures.

## What it chose

- **Rule `b` as registered** reused almost never: median 0 old neurons read on nested B1..B4 and 0 on four operations (share of later stages that reused: 0 against 0). On the chain it reused in 3.4 neurons per stage on average but still lost (1.56).
- **Rule `b0`** reused on all seven later stages of the chain in every tuning run, and on 11.4 old answer neurons per task on eight operations. On different operations it reuses just as readily as on the chain (3 to 5 of 7 later stages), so it is **not** choosing by relatedness. Its loss fall per unit of work in the 10-step trial did not separate the chain from operations at any threshold I tried (margins 1.0, 1.5, 2.5, 3.5, 5, 20: either all of the chain's reuse stages were lost or the operations were still reused).
- **Nested B1..B4 do not pay**: reading B1's answer neurons gives no saving for B2 (`a2` costs 2.7 times S1 at 4 tasks); these tasks are learned cheaply by a fresh block, 0.67 times S1. The chain pays because each task is exactly the previous answer plus one new input.

## Cost per question afterwards and memory (median against S1)

Per question = multiplications to answer one question of a task in the final network, averaged over tasks. Memory = stored numbers.

| Learner | Family, tasks | per question | memory |
|---|---|---|---|
| fresh_w / b | operations 8 | 0.66 | 0.66 |
| fresh_w | mixed 8 | 0.78 | 0.78 |
| `b0` | chain 8 | 1.03 | 0.25 |
| `a2` | chain 8 | 0.99 | 0.26 |
| `b0` | operations 8 | 1.23 | 0.66 |
| `shared` | operations 8 / mixed 8 | 4.8 / 7.8 | 0.60 / 0.97 |

Per-question cost is lower than S1 only where each task keeps its own small block (about 0.66). Reading old answers makes a later task run the old tasks' networks, so on the chain the per-question cost is about 1.0 although the stored numbers are 0.25.

## Freezing against lessons

Replacing freezing by lessons with all weights open (`open`, and `c`, which also switches to fresh neurons when old tasks slip) is much worse in every family here: 2.4 to 4.8 times S1 on 2 to 4 different operations, 56 at 8; nested 4 failed on 10 of 10 runs; chain 8: `open` failed on 5 of 5 (55 times S1) and `c` costs 2.8, against 0.18 for frozen reading. The only place lessons did well is round seven's learner on nested B1..B4 (`shared`, 1.36 times S1, 0.83 times S7). Lessons here keep old tasks but do not give the saving that frozen reading of answer neurons gives on the chain. Freezing costs memory only for neurons that are never changed again, and no old task needed a lesson.

## Experiments (registered before they ran, verdicts computed)

- `d001-two-extremes-one-code-base`: **supported** (all five parts).
- `d002-hybrid-ratio-as-tasks-added`: **refuted**. Rule `b` was not below 1 on operations at 8 (1.19) or mixed 8 (1.16), and its ratio rose with tasks on operations (0.94 at 4, 1.79 at 16). It held on nested 4 (0.68) and mixed 16 against mixed 4.
- `d003-what-did-it-choose`: **refuted** (nothing reused on either family).
- `d004-cost-per-question-and-memory`: **supported** (0.66 and 0.82 per question, same for memory).
- `d005-freezing-against-lessons`: **supported**.
- `d006-choose-cheap-read-of-old-answers`: **supported** (`b0` on the chain 0.18 against 0.5; above fresh on operations 8 and mixed 8). Registered after its runs started but before results were read; its settings came from tuning seeds, after I had seen `b` fail on the test seeds.

## How sure I am

Sure of the direction in each row: the 10-seed ranges in `table_main.txt` do not cross 1 for `fresh_w` below 1 (except on mixed and number-relation families at 4 to 8 tasks, where one or two runs reach 1.8), or for `b0` on the chain (0.12 to 0.69). Less sure of the size of the `fresh_w` saving: it comes partly from my learner (one hidden layer, growth, warm-up on 32 questions, answer neurons that need no outer layer) and not only from choosing, and S1 and S7 do not get the warm-up. S1's grid stops at 64 neurons, which is where the bracket tasks B3 and B4 and the deepest chain tasks sit, so their baseline may be too high. Sixteen-task cells have 5 seeds in places. `b0` and `bcap` were added after seeing `b`. The `fresh_w` cost on the chain (1.91) is above 1 because 16 starting neurons plus growth is wasteful on tasks that need 64; I did not tune that. I did not run the 16-task chain (the family has no members beyond 8).

**Command that would most quickly show me wrong (about 20 seconds for 3 seeds not used, writes to `cache/rows_verify_*`, not to the registered files):**
`cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/decide && taskset -c 0 ../../../.venv/bin/python run_main.py nested 8 900,901,902 fresh_w,a2,b0 verify && ../../../.venv/bin/python agg.py verify`
I claim `a2` and `b0` come out near 0.2 and `fresh_w` near 1.8 (checked now: 0.17, 0.23, 0.15 for `a2`; 0.19, 0.84, 0.14 for `b0`; 1.80, 1.73, 1.82 for `fresh_w`). The same on `ops 8` and `mixed 8` with seeds 900 to 904: `fresh_w` 0.65 to 0.92 and 0.30 to 0.62, `b0` 1.29 to 1.52 on operations (about 2 times `fresh_w`) and 0.30 to 1.32 on mixed.

## What I would do next

1. Find a way to tell nested from unrelated before paying (ideas i243 to i245 in the idea log): a cheap check of how well old answers already predict the new task, for example the best linear fit of the new task's answers on the old answer neurons, with no training of new neurons.
2. Stop the trial cost from growing with the number of old tasks (each option runs every old network over the trial questions): keep old answer neurons' outputs on a shared question set.
3. Give the separate baselines the same warm-up, and extend S1's size grid above 64, before quoting any ratio against them as final.
4. Make a nested family with more than eight members and test the 16-task chain.

## Mistakes caught on the way

1. `from ul import *` replaced my `HERE`, so my first baseline caches were written into `growing_networks/work/unrelated/cache/`; I moved the two files into `decide/cache/` and the `unrelated` folder is clean again (checked with `git status`).
2. Old blocks read columns they never saw in training (random weights on constant columns); fixed by giving each block only the columns not constant on its task.
3. Fresh and reuse trials initially had different column counts on the 32-question subset; fixed by fixing the columns from the full task.
