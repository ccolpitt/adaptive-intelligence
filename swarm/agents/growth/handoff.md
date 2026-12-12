# Handoff: growth

Written 2026-12-12 01:11 UTC (started 00:44:58). Nothing is running. All code is in `growing_networks/work/growth/`; every result is a registered experiment (ids `gr001` to `gr010`, records in `growing_networks/records/experiments.jsonl`), raw numbers in `gr00N_results.json` next to the code. No file outside my two folders was touched.

## The five questions, plainly

**1. Is the network full, or just slow?**
Error alone cannot tell. A network that already has its node sits on a flat plateau that looks exactly like a full network (gr001: the g000 stall test fires on 55% of seeds that already have the node, 100% at a lower rate). The tell is the gradient: on a plateau that is about to be escaped it grows; on a full network it stays at or falls to zero. Best rule found: WHEN error fell under 1% over 50/rate steps AND the gradient norm is not more than 1.05 times its value 25/rate steps ago AND the task is not mastered, DO add a node. With windows in learning time (steps x rate) the false-add rate on a network that already has its node is 5% at rate 0.5, 15% at 0.2 and 0.1 (gr010, 20 seeds each); it never fired on and/or and never missed a full same/different network (20/20 each). The 15% is not solved; the aligned start (question 2) makes a spurious extra node cheap to avoid. A cascade-style "would a new node help" test (gr001) added nothing, because a node is always correlated with a residual error.

**2. Reaching the smallest network.**
Yes, 100%. Rule: when the stall test above fires, add a node whose incoming strengths come from the best of 24 candidates trained 80 steps to correlate with the remaining error, and whose outgoing strengths are plus or minus 0.1, signed to reduce the error (gr005: 100 of 100 runs, five tasks: same, different, same_ab, same_bc, parity3; median 105 steps, 100 of which are the wait). Simpler variants (gr002, 20 seeds each, 2-input same/different): g000 rule 11/20 at one node; wait 600 steps 18/20; new node strengths N(0,1) 20/20; the gradient test alone 20/20. Starting strengths are fragile with three inputs: N(0,1) fails 45% (gr004) and N(0,0.3) is 16 to 19 of 20 depending on the seed set. The aligned start removes that fragility. Prediction in gr004 was refuted: 0.3 looked perfect on the seeds I tuned on (0-19) and was not on fresh ones.

**3. A second skill without losing the first** (gr003 pairs; gr008 five skills in a row; one output node per skill).
- plain: A kept 0.84 to 0.88 on average (worst seed 0.75) when B's error can reach A's node; 1.00 when A needs no node. Five skills in a row: 0.935 (worst seed 0.62).
- revisit: keeps A (1.00) but costs 4.2x the examples for one pair (3504 vs 840), 6x over five skills (20,972 vs 3,376), and mastered all five on only 15 of 20 seeds (gr008) because joint error stalls and nodes pile up.
- protect by freezing: set plasticity to 0 on the incoming connections and bias of every hidden node whose silencing lowers an old skill. Keeps 1.000 on 20/20 seeds, no extra examples. Protecting softly (plasticity 0.1) does nothing: same as plain.
- grow-frozen (freeze all hidden nodes, add one aligned node at once): keeps 1.000, 944 examples over five skills, but adds a node even for a skill that needs none (5 nodes vs 4).
Best rule: WHEN a new skill starts, DO freeze the incoming connections of every hidden node with dependence over 0 on any old skill; grow only when stalled.
Table for five skills (rows: after learning skill i; columns: skill j) is in `gr008_results.json` (`kept_matrix_mean`); for plain the old-skill columns fall to 0.84-0.97 and the not-yet-learned columns sit near 0.5.
When the network is full (hidden-node cap, gr009): freezing keeps one skill per node (2.00 / 3.00 / 4.00 skills fully mastered at cap 2 / 3 / 4) and refuses the newest; revisit does worse (1.25 / 3.05 / 3.75) and degrades old skills while failing to learn the new one. I predicted the opposite; refuted.

**4. Does knowing A make B cheaper?** (gr006; A = same_ab, 20 seeds)
Yes, when B can be read off a node A already built: different_ab 5 steps vs 106 from scratch, same_ab AND c 7 vs 131, same_ab OR c 7 vs 131 (40-56 examples vs 848-1048), with no new node and A kept at 1.00. No saving at all when B needs a feature A lacks: same_bc 105 vs 106, same_ab XOR c 105 vs 106. Caveat: the scratch cost is mostly the 100-step wait to learn that a node is needed. The saving is therefore "knowing that a node is already there", not faster learning of the same feature.

**5. Remove what is idle** (gr007; 9 tasks, 20 seeds each)
Grow with the wasteful g000 rule, then try removing each hidden node (least dependent first) and each connection (weakest first), keeping a removal if gradient descent re-masters within 300 steps. Result: the proven smallest network (hidden nodes and connections, from the yardstick) on 180 of 180 runs, every task still mastered. g000 alone reaches it on 6/20 for same/different and 0/20 for same_ab and same_bc. Removing nodes alone gets hidden exactly right but leaves 2 extra connections on the 3-input equality tasks. Cost of the removal trials in steps was not measured.

## What I assumed
- One output node per skill (language agent's l002 found this masters more reliably than one shared output with a signal input).
- New nodes are wired to every output, with weight 0 to outputs of skills not being learned. Wiring only to the current skill's output removes interference entirely (my first design, which made every arm look the same).
- Yardstick (smallest hidden nodes and connections) is the `tasks` agent's table; I did not recheck it. For 3-input tasks I defined my own task objects in `ma.py`; the protected files are untouched.
- Tanh, signed representation, learning rate 0.5 unless stated, tasks with 2 or 3 inputs and complete question lists (no sampling).

## What I verified
Each experiment has a prediction written before the registered run, a control arm, 20 seeds and a verdict from `protocol.judge`. Seed sets differ per experiment (0-19 for design, then fresh sets 100-119, 200-219, 300-319, ..., 800-819). Pilots on 3-10 seeds shaped the design of gr003, gr008 and gr009 (see notes.md); those predictions were therefore written after a pilot of the design, not blind. Verdicts: gr001, gr002, gr003, gr005, gr006, gr007, gr008 supported; gr004, gr009, gr010 refuted (details above). `language` reproduced my gr002 arms bit for bit in its JSON strategy language (320/320 runs), so the rules are expressible. The aligned node and the learning-time windows are not yet in that language (needs: `pull` of a node that does not exist, window as a function of rate).

## What I would do next
1. Put the aligned node and rate-scaled windows into the strategy language and ask `search` whether random search rediscovers either; ask it to beat "freeze every node with dependence over 0" on kept, examples and size together (posted on the board).
2. What to do when full: when the cap is reached and the newest skill stalls, unfreeze the node with the smallest dependence, or merge two nodes. Needs the yardstick for several skills on one network (is 2 or 3 nodes enough for four skills at all?).
3. Count the cost of removal trials; try removing during training instead of after.
4. Larger tasks (4 inputs, numbers from `tasks`) to see whether the 100-step wait and 24-candidate search scale, and whether freezing still wins over revisit when skills share more.
5. Replace the node-silencing dependence with the size of each connection's pull, which costs one pass instead of one per node.
6. Close the last 15% of false adds at low rates (a longer baseline for the gradient trend, or testing whether the node's own incoming gradient is growing).

## Unsure
- The 100-step wait inflates every "steps" number; examples are only comparable within a table.
- gr008's node count (4 vs 5) depends on skills that happen to need a node; with other tasks the grow-frozen waste could be larger.
- Only 2 and 3 input Boolean tasks; nothing here says the rules hold at real size.
