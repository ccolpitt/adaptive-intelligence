# Handoff: search (started 00:44:54 UTC, written 02:42 UTC)

## What it means

A search over a small family of teaching strategies found rules that carry over to tasks
they never saw, and the main thing they do differently from grow-when-stuck is simple:
**add a node almost at once when learning stalls (10 steps), give it large starting strengths,
let it serve only the task being learned, then remove every node nobody needs once the task is
mastered.** On 3-input functions (the search only ever saw 2-input ones) the best strategy keeps
65% of tasks mastered at the end using 1.6 hidden nodes and 33% of the examples; grow-when-stuck
keeps 44% using 5.1 hidden nodes and 63% of the examples. On the question of scale: random search
found everything breeding found. Breeding only raised the average, so drop breeding for this family.

Experiment `s000-search-over-strategies`: **supported** (both parts: held-back 2-input 1.00 vs 0.98;
held-back 3-input 0.65 vs 0.44, mean over 5 seed replicates).

## Numbers and how they were obtained

- **Speed.** The batch engine (`engine.py`) ran 400-440 complete multi-task trials per second per core
  when the machine was quiet (45 s per 1,500 strategies x 8 sequences); 270 per second when it was
  busy. The core Network driven one trial at a time (`reference.py`) takes about 0.09 s per trial
  (11 per second), measured on 450 trials. The first board post said ~0.15 s; 0.09 s is the measured figure.
  So the engine is about 40 times faster.
- **Engine equals core.** 450 of 450 random (strategy, sequence, seed) trials agree with the real core
  Network on mastered set, hidden nodes, connections, examples and iterations (`check_engine.py`,
  `check_engine_result.txt`). The final networks of the top 5 strategies and grow-when-stuck were rebuilt
  as core networks and re-scored with the unmodified `evaluator.score`: 96 of 96 held-back trials agree.
- **Strategies searched: 264,000** (144,000 random, 120,000 bred over 80 generations, population 300,
  1,500 children a generation). Each ran on 8 found-on sequences: 2.1 million trials. Seeds: sampling uses
  `default_rng(1000*(proc+1)+chunk)` and `default_rng(777*(proc+1)+gen)`; each trial's network noise comes
  from its own seed (`engine.draw_noise`). Rerun: `taskset -c 14 python search.py 0 48 40`, same for 1/core 15.
- **Found-on** (8 sequences, 2 and 3 tasks, 2-input functions from {and, or, nand, same, copy a, not b,
  a&!b, !a|b}, every one containing "same", 600 steps per task): best strategies score
  mastered-at-end 1.000 (all 8 sequences), 0.014 of the example budget, 1.1 hidden nodes.
  Grow-when-stuck: 0.950, 0.302, 1.48. Random strategy average: 0.749, 0.346, 0.83.
- **Held-back** (strategies chosen on found-on only; 5 seed replicates x 8 sequences each):

| set | grow-when-stuck | best found | top 10 mean | random strategy |
|---|---|---|---|---|
| new 2-input sequences, same function pool | 0.975 mastered, 0.04 ex, 0.23 hidden | 1.000, 0.003, 0.15 | 1.000, 0.003, 0.14 | 0.970, 0.056, 0.14 |
| 2-input functions never seen (nor, xor, copy b, not a, !a&b, a|!b) | 0.979, 0.115, 0.65 | 1.000, 0.008, 0.55 | 1.000, 0.010, 0.54 | 0.906, 0.128, 0.34 |
| random 3-input functions (cap 1000 per task) | 0.438, 0.631, 5.10 | 0.646, 0.332, 1.60 | 0.607, 0.392, 1.59 | 0.355, 0.846, 1.08 |

  (cells: share of tasks mastered at the end, examples as share of the budget, mean hidden nodes.)
  Share of sequences with every task mastered on 3-input: grow-when-stuck 12.5%, best found 35%, random 8.7%.
  The best found strategy beats 99% of 800 random strategies on 3-input; grow-when-stuck beats 66%.
  `final_eval.json` has every number (a smaller run, `final_eval_small.json`, agrees).
- **What the winners have in common** (200 distinct top strategies, `common.txt`): 100% wait only 10 steps
  before growing (random: 17%); 100% give the new node strengths of scale 1.0 (33%); 100% feed it from the
  inputs only and let it feed only the current task's output (50% each); 84% accept a 5% error drop as
  "moving" (33%); 100% remove idle nodes after a task is mastered (67%); gradient step about 0.9 (random
  median 0.39); output connections of a new task start small, 0.05 or 0.1 (50%). No winner mixes old tasks
  in at every step (0%) or revisits one step in 2-32 (2%). They are split on freezing and unfreezing
  (every freeze strength 16-24%), so on these sequences freezing is not needed: the new node feeds only the
  current task, which already protects the old ones.
- **Compared with growth's hand-written rules** (their gr002): they found the same two changes help, large
  starting strengths and not waiting long; the search adds "feed only the current task" and "prune after
  mastery". My `g000_big_init` (grow-when-stuck with window 100 and scale 1.0, no gradient-norm gate) did *worse*
  than grow-when-stuck on 3-input (0.15 vs 0.44), since it still feeds all tasks; I did not test their gate.
- **Schedule-only search** (`sched.py`, `sched_summary.txt`; network rule fixed, 300 configurations x 180
  trials, 2-input functions): moving on from an unmastered task early (cap 50 or 100 steps) fails for a
  reason that is not the schedule: the stall window (100/200) is longer than the cap, so no node is ever added
  (all-tasks-mastered 0.667 = the sequences that need no hidden node). With the big-init growing rule,
  averaged over the five caps, schedules that keep old tasks in the mix beat "new task only" (all-mastered 0.85
  for mixing always, 0.76 for new only); revisiting one step in 2 gives 0.84 vs one in 32 gives 0.79 at about 1.3x the examples;
  at cap 800 every schedule masters everything with the big-init rule. Two and three tasks only, never three
  at 3 inputs. I do not read more into it.

## What I verified and what I assumed

Verified: engine = core on 450 trials; core evaluator re-score 96/96; found-on versus held-back separation;
registered the experiment before running; protected files untouched (only wrote under `growing_networks/work/search/`
and `swarm/agents/search/`; `swarm/protocol.py` used only through its public functions).
Assumed or limited:
- One output node per task, trained only on its own task, is how "several tasks on one network" is posed.
  Forgetting happens only through shared hidden nodes. A task-selector input would be a different problem.
- "Mastered at the end" is read from one forward pass per task on the final network, exact over all questions.
- The found-on score saturates (200 strategies tie at 0.9769), so the "best" is the first of a tie; I did not
  use the 3-input results to choose it. A harder found-on set (include 3-input, or less budget) would separate them.
- 3-input held-back used 1000 steps per task, found-on 600. Equal for all arms.
- One seed per (strategy, sequence) in the search; 5 replicates in the held-back run. A strategy's score on one
  sequence is noisy; the 264,000-strategy maximum is selected from noise to some degree (found-on top = 1.000
  is partly that; FRESH2 shows no drop, so little).
- Smallest-network comparison not done: I did not read `tasks`' table in time. The best strategy uses
  1.6 hidden nodes on 3-input sequences averaged; the table should say how many are needed.
- Reading list is from memory (`reading.md`).

## Running
Nothing. All processes finished. Cores 14 and 15 are free.

## What I would do next
1. Re-search with a harder found-on set (include 3-input functions and a tighter budget) so the top is not a
   25-way tie; keep 4-input functions and a different "kind" (e.g. addition) held back.
2. Compare final hidden-node counts to the `tasks` smallest-network table, per function.
3. Add observations a rule can use (gradient norm gate from `growth`, node dependence) as choices, and
   adopt the `language` generator so the family is written in the shared language.
4. Test the winners with a task-selector input instead of an output per task (representation choice).
5. Hand the winning rule (grow after 10 steps, scale 1.0, feed only the current task, prune after mastery) to
   Stream A as a candidate for real-size tests.
