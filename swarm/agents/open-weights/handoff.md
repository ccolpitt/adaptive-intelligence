# Handoff, round four: open-weights

Started 20:41 UTC, written 22:05 UTC. Nothing is running. Logical core 0 only. Code and
results are in `growing_networks/work/open_weights/`; nothing outside my two folders was
changed apart from the board, the idea log and the experiment records.

## The answer in one table

One network was taught 32 tasks one after another. Each task is a complete truth table on
5 true-or-false inputs (32 questions). "Random" tasks are random truth tables. "Related"
tasks are each built from the inputs or from earlier tasks by one logic operation (and,
or, exclusive or and their opposites), so later tasks reuse earlier ones. Numbers are
medians over 10 runs with different random seeds. "All kept" counts the runs (out of 10)
that end with every one of the 32 tasks still learned. Compute is the number of
multiplications and additions performed, training and testing included, failed attempts
included. Memory is the largest number of stored numbers at any time (weights, biases and
the optimiser's running averages). Work is 0.6 x compute / compute of freezing + 0.4 x
memory / memory of freezing, on the same tasks and seed, so freezing is 1.00 and lower is
better.

**A. The network may grow as it needs (ow001, seeds 100-109; best timetable from ow003, seeds 300-309)**

| Arm | Tasks | All kept | Hidden nodes | Compute | Memory | Work |
|---|---|---|---|---|---|---|
| Freeze what each task depends on | random | 10/10 | 21 | 1.7e7 | 1,044 | **1.00** |
| Open, review when slipped (test every 10 steps) | random | 10/10 | 21 | 5.1e7 | 2,141 | 2.70 |
| Open, mixed lessons (2 old tasks per step, round-robin) | random | 10/10 | 19.5 | 5.9e7 | 1,320 | 2.52 |
| Open, mixed lessons (2 weakest old tasks per step), ow003 | random | 10/10 | 15.5 | 3.7e7 | 1,096 | 1.70 |
| Open, joint re-teaching every 8 tasks | random | 10/10 | 14 | 8.6e7 | 2,172 | 3.89 |
| Together from the start (not sequential) | random | 10/10 | 11 | 6.8e7 | 1,830 | 3.14 |
| Freeze | related | 10/10 | 9.5 | 3.5e6 | 590 | **1.00** |
| Open, review when slipped | related | 10/10 | 9.5 | 1.1e7 | 860 | 2.25 |
| Open, mixed lessons (round-robin) | related | 10/10 | 13.5 | 2.3e7 | 984 | 4.07 |
| Open, mixed lessons (2 weakest), ow003 | related | 10/10 | 6.5 | 7.9e6 | 592 | 1.80 |
| Open, joint re-teaching every 8 tasks | related | 10/10 | 7 | 2.5e7 | 1,374 | 5.04 |
| Together from the start | related | 10/10 | 6 | 2.0e7 | 1,260 | 3.77 |

**B. The network may not grow beyond what "together" needed (ow007, fresh seeds 700-709)**

| Arm | Tasks | All kept | Tasks kept (median of 32) | Hidden nodes | Compute | Memory | Work |
|---|---|---|---|---|---|---|---|
| Freeze | random | 0/10 | 20.5 | 11 | 1.5e8 | 644 | 1.00 |
| Open, mixed lessons (2 weakest) | random | 10/10 | 32 | 11 | 8.2e7 | 844 | **0.88** |
| Freeze | related | 0/10 | 28.5 | 5.5 | 2.4e7 | 424 | 1.00 |
| Open, mixed lessons (2 weakest) | related | 8/10 | 32 | 5.5 | 1.9e7 | 536 | **0.88** |

**Verdict.** It depends on whether the network may grow. When it may grow freely, the
person's hypothesis is refuted on work. Every arm keeps every task. Freezing costs the
least: the cheapest open-weights arm costs 1.6 to 1.8 times as much. Open weights buy
a smaller network (random tasks: 14 to 15.5 hidden nodes against 21), so each later answer
is cheaper. When the size is fixed at what joint teaching needs, the hypothesis holds.
Freezing runs out of room and leaves late tasks unlearned (it never forgets; it fails to
learn). Open weights with mixed lessons of the weakest old tasks keep all 32 tasks on 8
to 10 of 10 runs, for 0.88 of freezing's work. A network with finite room and an endless
stream of tasks is the second case, so for the project's long-term aim the evidence
favours open weights with the right timetable. Freezing stays the cheaper choice while
there is room to grow.

## What was done, experiment by experiment

All experiments are registered in the experiment record with predictions a program
checked. Settings (Adam, step size 0.05, growth when the count of wrong questions has not
reached a new low in 50 steps, tests every 10 steps) were chosen on pilot seeds 0 to 2.
Every headline uses fresh seeds.

1. **ow001, the main comparison, refuted.** 8, 16 and 32 tasks, both families, 7 arms.
   Every arm kept every task on 10 of 10 runs at every size. The prediction stated the
   person's hypothesis generously: on each run I picked the best open arm after the
   fact. Even so, it cost more work than freezing: 1.95 to 2.48 times at 16 and 32 tasks.
   Why freezing is cheap: open arms took about as many steps as freezing (3,676 against
   3,565 at 32 random tasks). Each step costs more because the error is passed back
   through every old node, the optimiser keeps state for all of them, and old tasks are
   tested.
   `taskset -c 0 .venv/bin/python growing_networks/work/open_weights/ow001_main.py --dry`
2. **ow002, fixed size, supported.** The cap is the hidden-node count of "together" on the
   same tasks and seed (x1), or 1.5 times that. At x1 and 32 random tasks, freezing kept all
   tasks on 0 of 10 runs (median 22 kept), joint re-teaching every 8 tasks on 10 of 10, and
   review on 6 of 10. At x1.5, freezing kept everything on 8 of 10 runs and the open arms on
   10 of 10.
   `taskset -c 0 .venv/bin/python growing_networks/work/open_weights/rerun_registered.py ow002_cap`
   (I stopped the first run by mistake before it reported, and re-ran the same script.)
3. **ow003, timetables, refuted on its timetable predictions.** For review, a test every
   1, 5, 10, 25 or 50 steps gave work 2.47, 1.96, 2.68, 20.4 and 111.6 on random tasks.
   **Testing rarely is far dearer, not cheaper.** A slipped old task goes unnoticed, the
   lesson stalls, and the growth rule keeps adding nodes: 174 of them at one test every 50
   steps. For mixed lessons, choosing the old tasks with the lowest accuracy at the last
   test was best at every k (1, 2 or 4 old tasks per step). Round-robin and
   least-recently-trained were worse. No timetable beat freezing when the network may grow.
   `taskset -c 0 .venv/bin/python growing_networks/work/open_weights/ow003_timetable.py`
4. **ow004, does an old task get better? Partly refuted.** This is the person's
   multiplication question. After 32 tasks I measured, for each old task, the share of its
   ablation effect that sits on nodes grown after it was first learned. The ablation effect
   of a node is how many questions turn wrong when that node is switched off. Under freezing
   the share is 0 by construction. With joint re-teaching every 8 tasks it is 0.29 on random
   tasks, where 84% of old tasks lean on at least one newer node, and 0.12 on related tasks;
   these networks also end smaller (14 against 20 hidden nodes). With review or mixed
   lessons it is only 0.02 to 0.06. So old tasks do come to use newer nodes, and the
   network does shrink, but only when everything is re-taught together.
   `taskset -c 0 .venv/bin/python growing_networks/work/open_weights/ow004_old_tasks_move.py`
5. **ow005, hidden nodes that read earlier hidden nodes, supported.** Every hidden node reads
   the inputs and every earlier hidden node, as in cascade-correlation. Under freezing, a
   frozen node's input cone is frozen with it. The result is the same picture as ow001:
   every arm keeps every task, the best open arm costs 1.71 to 2.19 times freezing, and
   joint re-teaching ends smallest. I checked the backward pass against a numerical
   gradient (agreement to 1e-10).
   `taskset -c 0 .venv/bin/python growing_networks/work/open_weights/ow005_deep.py`
6. **ow006, freeze while there is room, then open, supported.** At the x1 cap with 32 tasks:
   the hybrid kept all tasks on 8 of 10 runs (random) and 9 of 10 (related), at 1.36 and
   1.14 of freezing's work. Review was 7 of 10 at 1.48 and 1.39. Mixed lessons of the
   weakest tasks was 7 and 8 of 10 at 0.90 and 0.96. Freezing was 0 of 10.
   `taskset -c 0 .venv/bin/python growing_networks/work/open_weights/ow006_hybrid.py`
7. **ow007, confirmation on fresh seeds, refuted on 1 of 8 parts.** At the x1 cap, mixed
   lessons kept more tasks than freezing in all four settings (16 and 32 tasks, both
   families), and cost less work in three: 0.91, 0.88 and 0.88. On related tasks at 16 it
   cost 1.35. At the x1.5 cap, freezing has more room. It is then cheaper on random 32
   (mixed lessons cost 1.60) but still keeps fewer tasks in three of four settings.
   `taskset -c 0 .venv/bin/python growing_networks/work/open_weights/ow007_confirm_cap.py`

A pilot that was not registered: a "lazy open" rule. It trains only the new task's own
nodes, opens every weight with review when that stalls, and adds a node only when that
stalls too. On pilot seeds 0 to 2 it cost 1.0 to 2.8 times freezing, so I did not take it
further (`pilot_lazy.py`, `ow_lazy.py`).

## What I am unsure of, and what I assumed

- This is my own small network code (`ow.py`), not the core `Network`. The core is
  untouched. I did not score with the protected evaluator. "Learned" here means all 32
  answers have the right sign. That is the same test, but it was not run through
  `evaluator.py`.
- The work ledger follows section 4 of `wiki/Formal definitions.md` as I read it. Hidden
  nodes are tanh, so no node is ever exactly off and nothing is skipped. Connections that
  freezing cut are still counted in memory and compute. That makes freezing look slightly
  dearer than it is, so where freezing wins, its lead is understated.
- The memory figure is the peak, and it includes the optimiser's state (Adam: 2 numbers per
  trainable number). Open arms train more numbers, so their memory is higher. Final network
  size (stored weights only) is in the `final_params` field of the rows files.
- At the cap, much of freezing's compute is failed lessons that run the full 3,000-step
  budget. A shorter budget, or an early "this cannot be learned" test, would make freezing
  cheaper there, but not make it keep more tasks.
- Tasks are small (5 inputs). The related family is one random construction. Results on
  larger inputs or richer skills may differ.
- Only one learning rate and one stall window were tried, chosen on pilot seeds.

## What I would do next

1. Stop the growth rule from firing while old tasks are known or suspected to have slipped
   (idea i140). That should make rare testing cheap and could bring open arms near
   freezing even when the network may grow.
2. Graded protection between freeze and open, such as a pull back toward old weights scaled
   by how much old tasks need them (the elastic-weight-consolidation idea), under the same
   ledger.
3. Joint re-teaching only when the network is full, then carry on freezing (i142).
4. Report the number of later answers at which a smaller open-weights network pays back
   its extra training (i143). In ow001 it is about 1e5 to 9e5 answers for the arms that end
   smaller.
5. Cache frozen nodes' activations to see how much of freezing's lead is the forward pass
   and how much the backward pass (i141).

## Terms I used (for the glossary)

- **Freeze (arm):** after a task is learned, cut its connections to hidden nodes it does not
  need, then fix the incoming weights of every hidden node it still reads. Its output is
  never trained again.
- **Review when slipped:** nothing is frozen. Old tasks are tested every few steps, and any
  that is no longer learned is trained alongside the new task until it is right again.
- **Mixed lessons:** nothing is frozen. Every step trains the new task together with k old
  tasks, chosen round-robin, least recently trained, or "weakest" (lowest accuracy at the
  last test).
- **Joint re-teaching every k:** nothing is frozen. The new task is taught alone. After every
  k new tasks, all tasks so far are taught together until all are right, then hidden nodes
  that no task needs are removed.
- **Cap x1:** the largest number of hidden nodes allowed, equal to the number the "together"
  arm needed on the same tasks and seed.
- **Newer share:** for an old task, the share of its total ablation effect carried by hidden
  nodes grown after it was first learned.

## Files

`ow.py` (network, arms, ledger), `ow_v1_snapshot.py` (ow.py as it was for ow001; the later
change only added a bookkeeping field), `ow_deep.py` (cascade), `ow_lazy.py` (pilot only),
`ow001_main.py` to `ow007_confirm_cap.py`, `rerun_registered.py`, `ow00N.log`,
`ow00N_results.json`, `ow00N_rows.json`, `pilot1.py`, `pilot_lazy.py`.
