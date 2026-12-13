# Handoff: `unrelated`, round seven

Started 15:37 UTC, written 17:50 UTC on 2026-12-13. Logical core 1 only. Nothing is running. Code, caches and logs are in `growing_networks/work/unrelated/` (no weights saved). Raw per-seed rows are in `growing_networks/work/unrelated/cache/` (`ev_*.json`), the full table is `growing_networks/work/unrelated/table.md`.

## The plain answer

**With this learner, one network is cheaper than separate networks only when later tasks contain the earlier ones (nested tasks: B1 to B4 cost 0.83 times four separate networks, 0.64 times for two). For every other kind of relatedness I built, including different operations on the very same two numbers, the ratio is above 1, and it gets worse as tasks are added (different operations on the same numbers: 2.3 times separate at 2 tasks, 4.7 at 4, 13 at 8, 49 at 16).** So the saving does not grow with more tasks outside the nested case; the cost of lessons on old tasks and of a larger network grows faster than anything reused.

## What was measured

"Ratio" = compute of one network taught the tasks in turn, divided by the summed compute of one network per task, for the same seed (paired); median over 10 seeds (200 to 209, not used for tuning), with the range. Compute counts multiply-adds as in the milestone (a training step on q questions costs 3 times the connections times q; a test costs the connections times q; failed attempts count). Learner: the `brackets` two-layer tanh network, Adam, weights left open, lessons on the two most recent old tasks for the first ten steps and then only on old tasks found slipped, a task already fully right costs one test, at most 4,000 steps per stage. Both sides tuned on seeds 100 to 103: separate networks per task over sizes 12 to 64 and step sizes 0.03 or 0.1; the shared network over sizes 16 to 128 (32 to 192 for 8 and 16 tasks) and the same step sizes; a configuration counts only if at least 3 of 4 runs learn every question. A separate network is given only its own task's input columns (and no task selector); the shared network sees all columns plus a one-hot task selector where a family needs one. Tasks alone need 8 to 48 hidden neurons (the "less/greater" tasks in the 16-task different-operations family need only 12).

| Family (what is shared) | Tasks | Order | Ratio median (range) | Runs below 1 | Shared all right | Separate all right |
|---|---|---|---|---|---|---|
| nested: B1..B4 (each contains the one before) | 2 | easy to hard | 0.64 (0.37 to 1.81) | 6/10 | 10/10 | 10/10 |
| nested | 2 | reversed | 1.28 (1.18 to 1.42) | 0/10 | 10/10 | 10/10 |
| nested | 4 | easy to hard | 0.83 (0.48 to 1.00) | 9/10 | 10/10 | 10/10 |
| nested | 4 | reversed | 1.63 (1.20 to 2.20) | 0/10 | 10/10 | 10/10 |
| different operations, same two numbers (add, sub, max, absdiff, ...; same inputs and answer nodes) | 2 | easy to hard | 2.28 (1.77 to 3.42) | 0/10 | 10/10 | 10/10 |
| different operations | 4 | easy to hard | 4.72 (3.48 to 11.96) | 0/10 | 10/10 | 10/10 |
| different operations | 4 | reversed | 5.83 (4.23 to 9.13) | 0/10 | 10/10 | 10/10 |
| different operations | 8 | easy to hard | 13.21 (11.08 to 14.65) | 0/10 | 10/10 | 10/10 |
| different operations | 16 | easy to hard | 49.03 (42.16 to 61.88) | 0/10 | 10/10 | 10/10 |
| same operation (sum), different input pairs (disjoint pairs) | 4 | easy to hard | 26.19 (21.85 to 38.56) | 0/10 | 10/10 | 10/10 |
| same operation, overlapping pairs | 4 | easy to hard | 25.29 (20.44 to 28.46) | 0/10 | 10/10 | 10/10 |
| same operation, overlapping pairs, separate networks also given all 64 input columns (control, not registered) | 4 | easy to hard | 4.73 (4.00 to 5.76) | 0/10 | 10/10 | 10/10 |
| different skills (number relation, logic, brackets, number relation) | 4 | easy to hard | 8.76 (6.03 to 11.81) | 0/10 | 10/10 | 10/10 |
| different skills | 4 | reversed | 12.45 (7.63 to 22.47) | 0/10 | 10/10 | 10/10 |
| different skills, three skills alternating | 8 | mixed order | 25.41 (19.14 to 36.80) | 0/10 | 10/10 | 10/10 |
| random 8x8 tables on the same two numbers | 2 | easy to hard | 2.04 (0.13 to 2.90) | 1/10 | 10/10 | 9/10 |
| random tables, same pair | 4 | easy to hard | 8.69 (0.91 to 10.88) | 1/10 | 10/10 | 9/10 |
| random tables, same pair | 8 | easy to hard | 26.06 (4.27 to 30.56) | 0/10 | 10/10 | 9/10 |

The runs below 1 in the random-table rows are runs where one separate network hit the 4,000-step cap (it failed and cost the cap), not real savings. Nested at 8 or 16 tasks was not possible: the nested family has four members. Not run for lack of time: random tables on different pairs, and same-sum on different pairs, at 2, 8 and 16 tasks, the five-operation set named in the brief (add, subtract, less, equal, larger) as a separate family (the different-operations family contains them).

## The relatedness dial, in words

1. Nested (B1..B4): the answer to each task is built on the previous one. Pays, and only in easy-to-hard order (reversed it costs 1.3 to 1.6 times).
2. Same operation on different inputs: shares only the idea, not any wire. 25 times separate; about 5 times when separate networks are also given all 64 input columns, so most of the 25 is the shared network's wide input, but the 5 is real.
3. Different operations on the same numbers: shares the inputs and the answer nodes. 2.3 to 49 times, rising with the number of tasks. This is the closest case to "tasks that share something" and it does not pay.
4. Different skills: 8.8 times at 4 tasks, 25 at 8.
5. Random tables on the same two numbers: shares only the format. 2 times at 2 tasks, 8.7 at 4, 26 at 8. This is no worse than different operations at 8 tasks, so numbers shared between tasks give no measurable help with this learner.

## Experiments (registered before they ran; verdicts computed)

- `ur001-relatedness-dial-four-tasks`: **supported** (nested below 1; the sum, operations, skills and random-table families above 1; operations cheaper than random tables). Command: `cd growing_networks/work/unrelated && for a in "a_brackets 4" "c_ops 4" "b_overlap 4" "b_disjoint 4" "e_same_pair 4" "d_skills 4"; do taskset -c 1 ../../../.venv/bin/python run_fam.py $a; done` (about 5 to 15 minutes each, resumable from `cache/`).
- `ur002-more-tasks`: **inconclusive**: the two parts that needed `b_overlap_8` and `e_pairs_8` have no data (not run). The parts that ran hold: the ratio rose with the number of tasks for different operations (4.7 at 4, 13 at 8, 49 at 16).
- `ur003-mixed-curriculum`: **refuted** (prediction: second task of a skill cheaper than first, and than when taught right after the first). Order R_add, L_parity6, B1, R_max, L_xor_and_or, B2, R_absdiff, L_dnf (R number relations, L logic, B brackets). Median stage cost divided by the same task alone: R 5.6, 71, 187 (first, second, third); L 50, 77, 475; B 54, 7.2. Taught grouped (R, R, R, L, L, L, B, B): R 5.2, 17, 14; L 42, 99, 216; B 556, 9. A later task of a skill is not cheaper; it is dearer, because each stage also pays for tests and lessons on every earlier task over a network that must hold them all. The one exception is B2, which is cheap after B1 (7 to 9 times, against B1's 54 or 556): nesting again. Both orders cost 20 to 25 times separate in total (mixed 25.4, grouped 20.7), so grouping skills is somewhat cheaper than alternating them.
- `ur004-cheap-predictor`: **refuted**. Predictor: loss on task B after 20 training steps on a copy of the current network, divided by the same on a fresh network of the same size. Rank correlation with the stage cost ratio, per family (stages 2 on, 10 seeds 300 to 309): nested 0.55, different operations -0.20 and -0.17 (4 and 8 tasks), sum on pairs -0.60, random tables -0.33 and -0.30, skills -0.13; median -0.20; pooled over 330 points 0.00. The 20-step loss is lower on the used network than on the fresh one for every family (median ratio 0.3 to 0.95), so it measures a general head start, not reuse. Only nested has a positive correlation. A rule "share if the ratio is below 0.3" is right in 73 percent of cases only because sharing was cheaper in just 8 percent of the 330 stages.
- `ur005-which-neurons`: **supported** but with a caveat. A task "relies on" a neuron if switching that neuron off alone drops its fraction of fully right questions by 0.05 or more. Nested B1..B4 (shared network of 64 neurons): each task relies on 6.5 percent of neurons, 88 percent of neurons are relied on by no task (the code is spread out), mean overlap between tasks 0.36 against 0.02 for random sets of the same sizes. Different operations (24 neurons): each task relies on 86 percent of neurons, overlap 0.81 against 0.76 at random. Same-sum on overlapping pairs (96 neurons): 5.5 percent per task, overlap 0.38 against 0.02. Caveat: network sizes differ (64, 24, 96) and single-neuron switching measures only the neurons whose loss alone matters, so overlap is a lower bound on how much is shared. Neurons used by two or more tasks: 8 percent nested, 94 percent different operations.

## What I think it means

The saving from one network in round six came from reuse of an answer a previous task already computed, not from tasks sharing inputs, operations or answer nodes. Outside that, the shared network pays for a larger size (24 to 128 neurons against 12 to 32 for each separate task), lessons on old tasks at about 3 times the cost per step, and tests over every old task. A learner that wants one network for many different skills needs tasks written so that later ones contain earlier ones (compositional definitions), or a way to leave old tasks alone cheaply (the router agent's question), or it will cost 5 to 50 times separate networks with this learner.

## How sure I am

Sure of the direction (nested below 1, everything else above 1): 10 of 10 seeds in each family, and 5 of 5 on seeds 400 to 404 (`ur_verify.py`: nested 0.63, operations 4.4). Not sure of the size of the big ratios: they depend on the choices of this learner (lessons on two old tasks, tests every 10 steps, a one-hot selector, tanh hidden layers) and on size grids with few seeds (4 tuning seeds, 3 of 4 needed). The separate baseline is strong by design (own columns, tuned) and the 25 for sums on different pairs falls to about 5 when separate networks get the full input; I did not run that control for other families (the operations family has only two slots so it is unaffected). Nested at 4 tasks, 0.83, is weaker than round six's 0.71 because I tuned the separate side's step size too (0.1 instead of 0.03), which makes separate networks about 25 percent cheaper; the shared side's chosen step size was 0.03. I did not test other learners (product neurons, gates, router), which may change which families pay. The 16-task and 8-task shared sizes were searched only on a coarse grid; the optimum was interior (48) for operations at 16 tasks.

**Command that would most quickly show me wrong (about 15 seconds for five seeds, accepts any seeds):**
`cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/unrelated && taskset -c 1 ../../../.venv/bin/python ur_verify.py 500 501 502 503 504 505 506 507 508 509`
It prints the ratio for nested B1..B4 (I claim below 1) and for four different operations on the same numbers (I claim well above 1, near 4 to 5).

## Mistakes caught on the way (so the next agent does not repeat them)

1. First layout charged the shared network for 6 unused slots; fixed by building each family's layout from only the slots its tasks use.
2. My first shared learner started stages with no lessons and lost to milestone's by 40 percent; fixed to lessons on the last two old tasks for the first ten steps (now reproduces milestone's 2.19e9 and 1.64e9 on its seeds 200 and 201 exactly).
3. The skills family first had number-relation tasks on the same input block with no task selector, so they contradicted each other and the shared network never learned them; fixed by adding a selector. Earlier d_skills results (ratio about 80, 0 of 10 right) were discarded.

## Next

1. Run the sum-on-pairs and random tables on different pairs at 8 and 16 tasks, and the five-operation brief set (`run_fam.py c_brief 5`, `e_pairs`, `b_overlap`; resumable).
2. Test whether a compositional family at 8 and 16 tasks (each task one step on the previous answer, with enough tasks) keeps the saving: this learner's only winning case needs more than four nested members.
3. Re-run the dial with the router's gated learner or product neurons, to see whether any non-nested family drops below 1.

## Files

`ul.py` (families, learner, ledger), `ur.py` (tuning, evaluation, summary), `run_fam.py` (one family and number of tasks), `ur003_mixed.py`, `ur004_predict.py`, `ur005_firing.py`, `ur006_fullinput.py` (control), `ur_verify.py`, `ur_table.py`, `ur_report.py`, `register_12.py`, `register_345.py`, `cache/` (tuned sizes `sep_*.json`, `sh_*.json`; per-seed rows `ev_*.json`), `chain*.sh` and logs.
