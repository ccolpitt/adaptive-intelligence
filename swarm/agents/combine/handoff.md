# Handoff, round five: `combine`

Started 23:18 UTC on 2026-12-12, written about 00:40 UTC on 2026-12-13. Nothing is running. Logical core 3 only. All code, raw rows and logs are in `growing_networks/work/combine/` (about 1 MB, no weights saved). Nothing outside my two folders was changed except the message board, the idea log and the experiment records.

## The plain answer to the question in the brief

**Question:** with one shared answer neuron, a signed gate, open weights and mixed lessons, at a fixed size, does one network keep every task taught one after another, and what does it cost against separate networks?

**Does it keep every task? Yes, and nothing weaker does.** One network was taught 8, 16 and 32 truth-table tasks one after another (each task is a complete truth table on five true-or-false inputs, 32 questions; "random" tasks are random tables, "related" tasks are each built from earlier tasks by one logic operation). The network may have only as many hidden neurons as teaching all those tasks together needed. With the combined learner every task was kept on 10 of 10 runs at 16 and 32 tasks, for both families (experiment `cmb001`, seeds 500 to 509; 9 of 10 runs at 8 random tasks). The three other ways of holding tasks on one shared answer neuron do not: with no mixed lessons the network keeps a median of 1 task of 32; freezing every neuron an old task uses keeps a median of 20 of 32 (random) and 23.5 of 32 (related); fixing the old tasks' gates while weights stay open and lessons run keeps a median of 1 and 4 of 32. The same held with the improved design below (`cmb004`).

**What does it cost against separate networks? Less memory, more compute.** "Separate networks" means every task learned by its own small network (about 3 hidden neurons each for these tasks), summed. After the two design changes below (`cmb004`, seeds 800 to 809), at 32 tasks the shared network stores about 0.4 times as many numbers (954 against 2,476 for random tasks; 600 against 1,385 for related ones) but needs about 40 times the training compute for random tasks (4.3e8 multiply-adds against 1.0e7) and 27 times for related ones (4.2e7 against 1.5e6), and each later answer costs about 91 operations against 23 (random), 47 against 12 (related). So it does not break even on compute for tasks this small. With 1.5 times the minimum size (`cmb005`, seeds 900 to 909) every run kept every task and compute falls to 1.0e8 (random 32) and 2.6e7 (related 32), memory is 1,308 and 748; that is still about 10 and 17 times the compute of separate networks.

## One table of the arms (medians over 10 runs; seeds 800 to 809 for the designs, 500 to 509 for the arms of the first table)

"All kept" is the number of runs out of 10 that end with every task learned. "Kept" is the median number of tasks learned at the end. Compute is multiply-adds performed for training and testing, failed lessons included; switched-off neurons cost nothing. Memory is the largest number of stored numbers at any time, including the optimiser's two running averages per trainable number.

**Table 1: the arms of the brief (`cmb001`, 32 random tasks; shared answer neuron except where stated)**

| Arm | All kept | Kept | Hidden neurons | Compute | Memory | Share of neurons on per task |
|---|---|---|---|---|---|---|
| Combined: signed gate, open weights, mixed lessons | 10/10 | 32 | 27 | 2.0e8 | 1,593 | 0.86 |
| Control: answer neuron per task, open weights, mixed lessons (round four's code) | 10/10 | 32 | 11 | 1.05e8 | 844 | not applicable |
| Gate rows of old tasks fixed, weights open, mixed lessons | 0/10 | 1 | 27 | 2.5e9 | 1,593 | 0.77 |
| Everything an old task uses frozen | 0/10 | 20 | 27 | 3.2e8 | 1,107 | 0.68 |
| No mixed lessons (forgetting reference) | 0/10 | 1 | 16.5 | 1.8e7 | 935 | 0.68 |
| All tasks taught together (the mark to beat) | 10/10 | 32 | 27 | 3.0e8 | 3,393 | 0.84 |
| Separate small networks, summed | 10/10 | 32 | 2.75 each | 1.0e7 | 2,435 | not applicable |

At 32 related tasks: combined 10/10, 15.5 hidden, 6.4e7, 915; control 9/10, 6.5 hidden, 1.2e7, 592; gate rows fixed 0/10 (kept 4); freezing 0/10 (kept 23.5); no lessons 0/10 (kept 1); together 10/10, 15.5 hidden, 9.7e7, 1,989; separate 10/10, 1.4e6, 1,353. The 8-task and 16-task rows are in `cmb001.log`.

**Table 2: the improved design (`cmb004`, 32 tasks)**

| Tasks | Design | All kept | Hidden | Compute | Memory | Operations per answer |
|---|---|---|---|---|---|---|
| random | base (threshold 0.5, no direct columns) | 10/10 | 27 | 1.9e8 | 1,593 | 162 |
| random | threshold 0.1 | 9/10 | 16 | 3.0e8 | 944 | 105 |
| random | threshold 0.1 and direct columns | 8/10 | 12 | 4.3e8 | 954 | 91 |
| random | per-task-answer control | 10/10 | 11 | 7.9e7 | 844 | 72 |
| random | separate networks | 10/10 | 2.8 each | 1.0e7 | 2,477 | 23 |
| related | base | 10/10 | 16.5 | 5.2e7 | 974 | 89 |
| related | threshold 0.1 and direct columns | 9/10 | 6 | 4.2e7 | 600 | 47 |
| related | per-task-answer control | 8/10 | 6 | 1.5e7 | 564 | 42 |
| related | separate networks | 10/10 | 1.0 each | 1.5e6 | 1,385 | 12 |

## What was done and found, experiment by experiment

All six were registered before running (`growing_networks/records/experiments.jsonl`); verdicts are computed from the registered predictions.

1. **`cmb001-shared-answer-fixed-size`, verdict refuted, but only on two parts.** Keep-everything parts held (10/10 at 16 and 32 tasks, both families; better than freezing and than no lessons at 32 tasks). The prediction that the shared network would use less compute than separate networks failed (2.0e8 against 1.0e7 at 32 random tasks; 6.4e7 against 1.4e6 related). Command: `taskset -c 3 .venv/bin/python growing_networks/work/combine/cmb001_main.py` (about 25 minutes; prints the table from the saved rows, and `--dry` does not register).
2. **`cmb002-sparse-gates-protect`, verdict refuted.** Does a task touch only a few neurons? No. Cutting each task's gate row to the fewest neurons that keep it fully right leaves 21.3 of 27 (random, 32 tasks) and 10.2 of 15.5 (related). Does switching off the neurons a task does not need protect old tasks without mixed lessons? No: kept a median of 1 of 32, the same as without the cut. A penalty on the mean absolute gate (0.03 or 0.1) did not make rows sparser and at 0.1 lost a task on 1 to 3 of 10 runs at 16 tasks. The cut together with mixed lessons lowers operations per answer by 7 percent (random 32) and 20 percent (related 32). Command: `.../cmb002_sparse.py`.
3. **`cmb003-grow-only-when-lessons-fail`, verdict refuted, on one part only.** Adding a neuron only after 300 steps of mixed lessons fail keeps every task up to 64 tasks (10/10, both families), ends at 33 hidden neurons (random, 64 tasks) against 51 when growing at the first stall, and 32 for all-together; 24 of 64 random tasks and 16 of 64 related tasks needed an added neuron. Re-teaching all tasks together and removing unneeded neurons did not shrink the network (34 against 33) and doubled peak memory. Compute is about twice the first-stall rule. Command: `.../cmb003_grow.py`.
4. **`cmb004-direct-columns-and-threshold`, verdict refuted, on the two compute-below-separate-networks parts only.** Table 2. Command: `.../cmb004_design.py`.
5. **`cmb005-spare-room`, verdict supported.** With 1.5 times the minimum size every one of 20 runs keeps all 32 tasks (10/10 each family) and compute falls (random 1.0e8 against 2.4e8 at minimum size; related 2.6e7 against 3.7e7). Command: `.../cmb005_room.py`.
6. **Tuning, not registered, seeds 100 to 102:** `tune1.py`, `tune1.log`, `tune1_first.log`, `pilot*.py`. A penalty of 0.3 or more on gates made mixed lessons fail; starting old tasks' gates off or on made no clear difference; threshold 0.1 and direct columns cut the size from about 20 to about 10 at 16 random tasks (`pilot5.py`).

## What I built

`cmb.py` is the learner (documented at the top): question channel of 5 inputs coded +1 and -1; the task number reaches the network through a gate row, one learned number per task and hidden neuron, passed through tanh so it can be negative; hidden neurons are tanh and read only the inputs (hidden-reads-hidden was not used); one shared answer neuron with no bias; cross-entropy loss; Adam with step 0.05. A neuron whose gate is at most 0.5 in size is truly off for that task: it adds nothing and costs nothing. The gate numbers get the gradient as if the neuron were on, so a gate can switch a neuron on again. `cmb_direct.py` is a copy that adds the threshold setting and the direct columns (built by `make_direct.py`, then edited by hand for the threshold; with the options off it gives exactly `cmb.py`'s numbers, checked on `pilot4.py`). Round four's `ow.py` is imported unchanged for the per-task-answer control and for the task generator, so the same tasks are used.

## What I assumed and what I am unsure of

- **The ledger is mine.** It follows section 4 of `wiki/Formal definitions.md` as I read it, and the same convention as `ow.py`, but the shared design's compute counts only neurons that are on. Memory counts the whole gate table (one row per task so far) and the optimiser's running averages for what trains.
- **Separate networks are a strong baseline here** because five-input truth tables are tiny: each takes about 3 hidden neurons and a direct input path with a bias. Whether the comparison reverses for tasks with many questions per task or real structure shared between them is untested.
- **The fixed size is the hidden-neuron count of the all-together run of the same design on the same seed.** At exactly that size 8 to 10 of 10 runs keep everything for the improved design; spare room fixes it (`cmb005`). I did not search for the smallest spare room.
- **Tasks have 32 questions, every question is shown in training.** So "kept" means the table is learned, not that unseen questions are answered. I did not test mastery on held-back tasks with this learner; the shared-io results on structured instructions are the evidence for that and were not combined here.
- **`fail_steps` 300 in `cmb003` and the thresholds in `cmb004` were chosen on seed 100 to 102 only**, in 3 runs each.
- **Deterministic:** every run depends only on its seed, so reruns match exactly.

## What I would do next

1. Repeat the break-even on tasks with many questions per task, or tasks that really differ in which inputs they use (the six-input three-skill set), where separate networks would be larger and gate rows could be sparse (idea logged, i174).
2. Give the shared design the structured instruction of `shared-io` instead of one gate row per task, so a new task starts from related tasks' gates and held-back tasks can be tested.
3. An early stop for lessons that cannot succeed (idea i175): the arms that fail spend most of their compute on failed lessons.
4. Let hidden neurons read hidden neurons here too (round four found it halves the neurons bracket tasks need).

## To check me

Fastest (about 5 seconds), shows the saved numbers reproduce exactly: `cd /local/home/cmcol/projects/adaptive-intelligence && OMP_NUM_THREADS=1 taskset -c 3 .venv/bin/python growing_networks/work/combine/verify.py`. The most likely place to find me wrong is the compute comparison against separate networks, which rests on my reading of the ledger; the keep-everything result is the part I trust most.

## Terms I introduced (for the glossary)

- **Gate row**: one learned number per hidden neuron for one task; its tanh multiplies the neuron's output for that task. Same as shared-io's "signed gate".
- **Truly off / threshold**: a neuron whose gate is no larger in size than the threshold (0.5 by default, 0.1 in the improved design) contributes nothing for that task and costs nothing.
- **Direct columns**: six permanent extra inputs to the answer neuron (the five question nodes and a constant 1), read through the same gates as the hidden neurons.
- **Mixed lessons** (from open-weights): each step trains the new task and the two old tasks that did worst at the last test.
- **Cut** (my word): after a task is learned, its gate row switches off every hidden neuron it does not need, least ablation effect first, each cut kept only if the task stays fully right.
- **Grow on fail**: add a neuron only after 300 steps of mixed lessons have not learned the new task.
- **Separate networks**: every task learned by its own small network; compute and memory summed.

## Files

`cmb.py`, `cmb_direct.py`, `make_direct.py`, `ow` imported from `growing_networks/work/open_weights/ow.py` (not edited); experiments `cmb001_main.py`, `cmb002_sparse.py`, `cmb003_grow.py`, `cmb004_design.py`, `cmb005_room.py`; rows `cmb00N_rows.jsonl`, results `cmb00N_results.json`, logs `cmb00N.log`; `verify.py`; tuning `tune1.py`, `pilot*.py`, logs; `chain.sh`, `chain2.sh` (queue scripts).
