# Handoff, round four: vectors

Started 20:41 UTC, written about 21:35 UTC. Nothing is running. Code: `growing_networks/work/vectors/` (`vlib.py` network with node vectors, `vrun.py` task sequences, `vgate.py` gates, experiments `v001`..`v006`, logs `v00N.log`, results `v00N_results.json`). Core 4 only; no other folder touched. All commands: `cd growing_networks/work/vectors && taskset -c 4 ../../../.venv/bin/python <script>` with the thread variables set to 1.

## Verdict on the hypothesis so far

The node vector as a record is trustworthy, and related tasks do get similar vectors. But in this setup the record did not improve any of the three things it was meant to steer: where a new node reads from (no gain over reading the inputs only), what to protect (graded protection by vector never reached freezing's retention with fewer nodes or less work), and region formation (nodes lean only weakly toward one skill). Open weights did not beat freezing here. The gate version (version 2) did not protect better either. The tests have limits (below), so this is "not supported yet", not "disproved".

## What was built

A small numpy network (own folder, same rules as round three's growth code: signed code, complete question lists, one output node per task, error without the output's own slope, plain steps of 0.5, a node added when the count of wrong questions has not fallen for 100 steps). Hidden nodes may read earlier hidden nodes. Every hidden node has a vector with one entry per task: the running average (rate 0.05 per step) of the mean over questions of |activation x loss derivative with respect to the activation| gathered while that task is trained. Work: compute = multiplications actually performed (3 passes' worth per training step, only the trained task's output is computed); memory = stored numbers, counting the vectors only in arms that use them; combined = 0.6 C/C_ref + 0.4 M/M_ref against the named reference arm. Task sets: random5 = 32 random truth tables of 5 inputs; struct6 = 32 tasks of three skills on 6 inputs (logic on the first three inputs, logic on the last three, arithmetic and comparison of the two 3-bit numbers they spell), shuffled.

## Evidence (medians over 10 runs with fresh seeds each; records in `growing_networks/records/experiments.jsonl`)

1. **v001, the record against switching nodes off: supported.** Counting a node as mattering when removing it makes at least 4 of 32 questions wrong, the record separates mattering from not with area under the ROC curve 0.94 to 0.98 and Spearman correlation within a task 0.84 to 0.92, at 8 and 16 tasks, new nodes reading everything or only inputs. Fresh recomputation at the end is no better. Caveat: under freezing most nodes matter to most tasks (55 to 80 percent of pairs), so this tests ranking more than spotting idle nodes.
2. **v002, wiring a new node: refuted.** With freezing and 32 tasks: hidden nodes random5 24 / 23 / 23 (inputs only / everything / vector), struct6 14 / 16 / 16; tasks learned all 32 in every arm without a node limit; with a limit (12, 8 nodes) 15.5 / 14.5 / 14.0 and 28.5 / 27.5 / 27.5 of 32. Vector wiring cut compute by about a third against wiring to everything, but inputs-only was cheapest; combined work against inputs-only 1.62 to 1.68 (everything, vector) because the vectors count as memory. Most compute is each task's own output reading every hidden node, which no wiring changes.
3. **v003, protection by vector against freezing: refuted on the person's expectation, supported against no protection.** Tasks kept out of 32 (hidden nodes): random5 nothing 1 (8), freezing 32 (22), vector lam 100/1000/10000: 4 (15) / 13 (20) / 23 (21); struct6 nothing 6 (6), freezing 32 (15.5), vector 14 (12) / 26 (14) / 30 (15). Combined work against freezing at lam 10000: 1.22 and 1.26. Graded protection approaches freezing as it strengthens and saves at most about one node.
4. **v006, regions: refuted at my stated size.** Mean largest skill share per node 0.53 / 0.56 / 0.53 against 0.49 / 0.48 / 0.48 for shuffled labels (freeze with everything, freeze with inputs only, open vector lam 1000); above chance in 5, 7, 7 of 10 runs; same-skill task vectors are more alike (cosine 0.61 / 0.53 / 0.62 against 0.50 / 0.33 / 0.49). Groups from k-means do not match skills (purity 0.57 to 0.69).
5. **v004, pruning an output's reads by the record: refuted.** Removes only 2 to 8 percent of connections; the run is not cheaper (combined work 1.22 to 1.26). Ordering by connection strength does better (0.96 to 0.99).
6. **v005, gates: refuted.** Best start (gates mostly off): kept 1 (random5) and 18.5 (struct6) of 32 with 22 and 13 nodes; without a push toward off all gates stay on.

## Limits and what I am unsure of

- No review or replay of old tasks anywhere here; the open-weights agent covers that. Open weights might win once slipped tasks are repaired.
- Learning stops the moment every question is right, so margins are thin; that may be why pruning finds no slack and why open weights forget so easily.
- Task vectors are one-hot (one coordinate per task), not learned low-dimensional vectors; generalisation to a new task from a nearby vector (experiment 5) was not tested.
- v003's setting lam was tuned on pilot seeds 0 to 4 (values 10 to 10000); the arms use 100, 1000, 10000. Protection per node, not per connection.
- The old-task test in v001 used frozen networks only. I did not coordinate numerically with `shared-io`; my gate is a per-node, per-task multiplier on the node's own activation (code `vgate.py`), theirs is on a shared output.

## What next

1. Idea i131 variant: let a task's output read only nodes its record marks, chosen at the start by relatedness instead of after the fact.
2. Idea i132: protection by vector plus review of slipped tasks.
3. Idea i133: per-connection protection.
4. Experiment 5: start a held-back task's gates from the mean of related tasks' gates.

## New terms

- **Record** (node vector, version 1): per node, one number per task, a running average of attribution.
- **Gate** (version 2): a number between 0 and 1 per node and task that multiplies the node's activation.
- **lam**: the strength of protection by vector; a node's step is divided by 1 + lam x (how much another task leans on it, from 0 to 1).
- **Combined work**: 0.6 x compute + 0.4 x memory, each divided by the same figure for the named reference arm in the same run.
