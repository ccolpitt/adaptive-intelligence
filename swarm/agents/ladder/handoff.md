# Handoff from `ladder`, round four (20:42 to 22:55 UTC, 2026-12-12, logical core 3)

## The three plain answers

**1. How much does each task reuse?** Reuse is real and large up to the first bracket task, and real but
smaller for the big bracket tasks. I re-ran the round-three climb (one network, 16 tasks taught in order, binary
number codes, each hidden node reads only the inputs) on 10 new random seeds (200 to 209). For each task I set
each earlier hidden node's output to zero, one node at a time, and counted the nodes whose removal makes at least
one of the task's questions wrong (the *ablation effect* is above zero). Median over the 10 runs:

| task | earlier nodes it depends on | of nodes then existing | % of its multiply-adds spent in those nodes |
|---|---|---|---|
| copy, not, and, or, same | 0 (there are none) | | 0 |
| different | 1 | 1 of 1 | 60 |
| expr3 (three-term true/false) | 1 | 1 of 1 | 38 |
| equal / less / one_more | 1 / 2 / 2 | 33% / 73% / 41% | 5 / 69 / 35 |
| add | 5 | 5 of 7 | 57 |
| calc (calculator) | 7 | 7 of 19 | 32 |
| B1 (first bracket task) | 16 | 16 of 19 | 69 |
| B2 | 16 | 16 of 62 | 22 |
| B3 | 47 | 47 of 155 | 27 |
| B4 | 56 | 56 of 220 | 23 |

With every earlier node cut, 'different' answers 25% of its questions right, 'add' 0%, the calculator 2%, B1 11%,
B2 9%, B3 0.7%, B4 0%. So "add", the calculator, and B1 genuinely run on earlier nodes, as the coordinator's check
found, and B3 and B4 do too. Even so, for B2 to B4 about three quarters of the task's computation runs in nodes
built for the task itself, and reuse saved no steps there (B2 to B4 took about as many steps in the climb as alone).
The cheap attribution test (mean of activation times gradient of the loss) picks exactly the same nodes as the
ablation test for every task up to the calculator, 90% for B1, 91% for B2, 81% for B3 and 52% for B4 (it gets worse
for the large tasks). The same pattern holds with one-node-per-value number codes (5 runs).

**2. Why did the climb cost 5.7 times as much, and does it still?** The 5.6 (my re-run; 90% of runs between 4.5
and 6.8) was mostly the old way of counting, but not entirely. Median of the 10 per-run ratios of climb work to the
work of 16 networks each taught one task alone, under four ways of counting (defined in `lcore.py`):

| way of counting | climb / alone |
|---|---|
| old (every connection, every question, forward only; round three) | 5.6 |
| A: a connection costs a multiply-add only if its source node is not zero; training steps also pay a backward pass | 3.7 |
| B: as A, and only the connections on the way to the asked task's own answer nodes (the other tasks' answer nodes are switched off while one task is asked) | 2.7 (range 2.1 to 3.2) |
| C: as B, and earlier nodes the task does not depend on are switched off too | 1.6 (range 1.1 to 1.9) |

So about half of the 5.6 was counting (46% of the old-count work was other tasks' answer nodes, which nobody asked
about). The climb still costs 2.7 times as much compute as 16 separate networks under B. It stores 1.14 times the
numbers (10,200 against 9,250) but needs 220 hidden nodes against 322. Combined with the person's weights
(0.6 compute, 0.4 memory) it is 2.07 times the alone arm. Where the old-count work goes (median shares): the task's
own new nodes 9%, its answer nodes reading inputs 3%, earlier nodes it depends on 18%, earlier nodes it does not
depend on 23%, other tasks' answer nodes 46%. I also tested the guess that the cost is old nodes being recomputed on
the same questions every step (l004): caching them cuts 2.67 to 2.35 only. The cost sits in each new task's answer
nodes being connected to, and trained against, 150 or more old nodes at every step (B4 alone: 13 answer nodes times
about 155 old nodes, for about 9,400 steps, forward and backward).

**Break-even.** Under B the cumulative climb/alone ratio is below 1 only for the first few tiny tasks (0.6 at
'different'), is 0.9 to 1.3 from expr3 to B2, 1.46 at B3, and jumps to 2.67 at B4. Per task, the climb is cheaper
than alone only for 'not', 'and', 'different' and B1 (B1 costs 0.16 times as much as alone, the big win). There is
no point after which the climb as a whole becomes cheaper; B4 alone adds more than everything before it. Under C
the final ratio is 1.57, still above 1. Same shape with onehot numbers (final B ratio 3.07, 5 runs). Per-task curve:
`l001_table.md` section 3.

**3. What did letting hidden nodes read hidden nodes do to the brackets?** It halved the nodes they need, but only when
a new node may read every earlier hidden node. Medians, 7 fresh seeds (203 to 209, experiment
`l005-read-all-earlier-nodes`): B2, B3 and B4 together added 83 new nodes against 199 with inputs-only reading
(0.42 times); B4 alone added 13 against 63; the whole network ended at 99 hidden nodes against 219. B4 took
7,219 steps against 9,254 in the inputs-only climb, so the brackets do now take fewer steps in the climb than alone
for B3 (7,326 against 8,285 alone) and B4 (7,219 against 8,972). All 16 tasks stayed exactly right in all 7 runs.
The compute did not fall: climb/alone under B was 2.42 against 2.58 for the inputs-only climb on the same seeds,
because each of those nodes is read at every step. Reading only the 12 earlier nodes with the largest attribution
helped far less (150 bracket nodes against 199, 10 runs, `l001`); reading 40 gave 83, 104 and 110 on 3 runs. My
registered prediction for l001 ("under half the nodes") was refuted for the 12-source rule; l003's prediction
(reading all is no better than 12) was refuted too; l005's prediction (under 0.6 times, kept, work ratio above 2)
was supported. The coordinator's explanation (the single layer is why brackets are costly) is supported for the
number of nodes and steps but not for compute.

## Item 5 (remove what no later task reads, rescore with the protected scorer)
`l002-prune-climb-rescore`, 3 runs (seeds 300 to 302): after the climb I cut, task by task, reads of earlier
nodes that the task does not need (smallest attribution first, verified exact), then dropped nodes nobody reads. All
16 tasks stayed exactly right in all 3 runs when scored by `growing_networks/core/evaluator.py` (unchanged; reached
through two adapter classes in `l002_prune.py`). The saving is small: connections fell to 0.94, 0.96, 0.91 of before,
multiply-adds per answer by 6 to 8%. Registered prediction (below 0.9) refuted. Tidying after the fact does not
rescue the climb.

## What was run, and the commands
- Code: `growing_networks/work/ladder/lcore.py` (a copy of `r3_climb.py` with the accounting, the reuse tests and the
  `deep` option; verified identical to `r3_climb.py` on seed 10 binary through 'add': same steps, nodes, work, and l004
  reproduced l001's numbers exactly on 10 seeds). `r3_climb.py` itself is untouched.
- l001: `taskset -c 3 .venv/bin/python growing_networks/work/ladder/l001_run.py run` then
  `.venv/bin/python growing_networks/work/ladder/l001_collect.py` (writes `l001_table.md`, `l001_results.json`).
  Binary: 10 runs of each of four arms (climb or each task alone, inputs-only or deep-12). Onehot: 5 runs (stopped
  for time). Verdict (binary): refuted, only because of the 12-source prediction.
- l002: `... l002_prune.py 300 301 302`. l003: `... l003_sources.py` (edited between runs; the file's comment says
  how; seeds 200 to 202 for all-nodes and 40 sources, then 203 to 209 for all-nodes; 4 sources dropped).
  l004: `... l004_cache.py`. l005 = l003's second invocation (seeds 203 to 209).
- Representation: binary (3 nodes per number, digits +1 and -1) as primary, one-node-per-value for l001 only.
- Loss: round three's squared error, kept to match its numbers (the named control; round four's default is
  cross-entropy; not tried here).
- Nothing is running.

## Terms I used (for the glossary)
- **Ablation effect of a node for a task**: the task's accuracy minus its accuracy with that node's output set to zero.
- **Depended on**: ablation effect above zero (at least one question fails without the node).
- **Work definitions A, B, C**: see the table in answer 2; B is the one I would report as the honest compute of the
  climb; "old" is round three's count.
- **Deep climb / hidden-reads-hidden**: a new hidden node reads earlier hidden nodes as well as the inputs; "12
  sources" = the 12 earlier nodes with the largest attribution for the current task, "all" = every earlier node.
- **Cached**: frozen earlier nodes computed once per task and kept (l004).

## Caveats and what I am unsure of
- A node counted as "not depended on" may still be part of a redundant pair (removing either alone changes nothing).
  Single-node ablation understates reuse; "all earlier cut" accuracy (shown beside it) is the sturdier check.
- The backward pass cost is my approximation (2 multiply-adds per trainable connection on the asked path). The ratios
  A, B, C move by a few tenths if this changes; the order and the 5.6 old figure do not.
- "Zero source costs nothing" is only meaningful where inputs are sparse (one-hot slots, unused operators); the hidden
  activations are almost never exactly zero.
- Onehot has 5 runs, l002 has 3, l003 3. Binary headlines have 10 (l005: 7 fresh).
- `deep` uses random weights on the sources chosen by attribution; I did not tune the source weight scale.
- Cut tests in l002 re-score on the task's own full question list (every question is in the list, so exact).

## What I would do next (also in the idea log: i146, i147; I claimed i100, i102, i071)
1. i146: connect a new task's answer nodes to only the few earlier nodes with the largest attribution after a short
   pilot (about 200 steps); expect the compute ratio to fall from 2.7 towards 1.6 (l004 says the reads are the cost).
2. Combine all-nodes reading with that cut: nodes halve (l005) and reads are cheap.
3. i147: is there a common core of nodes B2, B3 and B4 all depend on?
4. Re-run with cross-entropy and zero-centred codes (round four defaults).
