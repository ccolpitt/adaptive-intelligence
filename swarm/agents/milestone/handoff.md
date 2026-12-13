# Handoff: milestone, round six

Started 2026-12-13 01:56 UTC, written about 03:05 UTC. Logical core 0 only. Nothing is running. Code, rows and logs are in `growing_networks/work/milestone/` (no weights saved).

## The answer

**Yes, for B1 to B4.** One network with 44 hidden neurons, taught B1, B2, B3, B4 in turn with weights open and mixed lessons, used a median of 2.21e9 multiply-adds in total (range 1.85e9 to 2.79e9 over 10 runs, seeds 200 to 209), against 3.11e9 for four separate networks (range 2.76e9 to 3.55e9). The ratio is **0.71, range 0.59 to 0.90 over the 10 runs**, below 1 in every run. All four tasks were right on every question at the end in 10 of 10 runs. On ten other seeds (300 to 309) the median ratio was 0.74 (range 0.66 to 0.95) and all four were right in 10 of 10. Memory: the shared network stores 2,168 numbers against 8,739 for the four separate networks at their cheapest sizes (0.25 times); against the four smallest separate networks (2,582 numbers) it is 0.84 times, but those smallest networks cost 3.3 times the compute and only 5 of 10 runs got all four right.

## Definitions (every number below uses these)

- Network: the `brackets` learner (`growing_networks/work/brackets/bnet.py`): two hidden layers, tanh, the second layer reads the inputs and the first layer, cross-entropy, Adam with step size 0.03, full batch, at most 8,000 steps per stage. B1 (27 questions), B2 (243), B3 (486), B4 (432) are the whole question sets of the bridge task layout (25 inputs). "Right" means every answer node has the right sign for every question.
- Compute counts multiply-adds. One question through a network costs C, its number of connections including biases. A training step on q questions costs 3 times C times q (forward plus 2 for backward). A test on q questions costs C times q. Training, lessons on old tasks and tests all count; failed attempts count.
- Separate networks: each task on a fresh network, tested every 25 steps (as `brackets` did). Shared network: the new task plus the two old tasks that did worst at the last test are trained at every step; tests of the new task and all old tasks every 10 steps; a stage ends when all tasks so far are fully right.
- "Same care in choosing sizes": for every task, and for the shared sequence, sizes 4 to 96 were tried on 10 runs (seeds 100 to 109), keeping sizes where at least 8 of 10 runs learn everything, then choosing the size with the lowest median compute. The results were then measured on fresh seeds 200 to 209. A larger network needs far fewer steps (B3: 1,562 steps at 24 neurons, 412 at 48), so the cheapest separate sizes are 12, 44, 56, 64 neurons for B1 to B4, much larger than the smallest sizes that work (6, 16, 24, 16). I use the cheapest sizes as the headline baseline because it is the stronger one; the smallest sizes are reported too.

## The bill (medians over 10 runs, seeds 200 to 209)

| Task | Alone: neurons, steps, compute | In sequence (44 neurons): steps, compute | Running total alone | Running total sequence |
|---|---|---|---|---|
| B1 | 12, 150, 5.4e6 | 40, 7.3e6 | 5.4e6 | 7.3e6 |
| B2 | 44, 288, 4.6e8 | 125, 2.3e8 | 4.7e8 | 2.3e8 |
| B3 | 56, 325, 1.40e9 | 140, 7.1e8 | 1.9e9 | 9.5e8 |
| B4 | 64, 300, 1.26e9 | 185, 1.20e9 | 3.1e9 (median of totals 3.11e9) | 2.2e9 (median of totals 2.21e9) |

Running totals are sums of per-task medians. In the sequence, the share of compute spent on lessons for old tasks is 42 percent, on tests 3.7 percent. In the B4 stage: 5.2e8 for the new task, 6.3e8 for old-task lessons, 4.8e7 for tests. Peak memory while training (weights plus Adam's two running averages, 3 times C): 6,504 for the shared network, 9,624 for the largest separate network.

Smallest-size separate networks (sizes 6, 16, 24, 16): 1.01e10 compute (median), 5 of 10 runs all right. Shared network at its smallest passing size (24 neurons, 9 of 10 right): 1.35e10, 4.3 times the cheapest separate bill. **The saving needs room: a shared network that is too small loses.**

## Experiments (registered before they ran; verdicts computed from the registered predictions)

1. **`ms001-milestone-bill-b1-b4`: supported.** Numbers above. Command: `taskset -c 0 .venv/bin/python growing_networks/work/milestone/ms_final.py` (resumable; about 8 minutes; table with `python growing_networks/work/milestone/ms_table.py`).
2. **`ms002-milestone-controls`: supported on its three registered parts, but one control is not clean.**
   - (d) Same size alone: four fresh 44-neuron networks cost 3.31e9, the same as the cheapest separate networks (3.11e9). **Size alone explains nothing**; the saving comes from teaching in sequence.
   - (c) Reversed order (B4, B3, B2, B1): all right in 10 of 10, median 4.44e9, ratio 1.42 (range 1.13 to 1.87). **The order matters: reversed it loses.** B4 first costs 560 steps and then the old-task lessons are expensive for B3 and B2.
   - (b) All four together from the start: 10 of 10 right, 905 steps, 7.2e9, ratio 2.32. Teaching in sequence is 3 times cheaper than together.
   - (a) Shuffled earlier tasks: B1 and B2 with shuffled answers had to be kept; B3 could not be learned on top in 8,000 steps in 10 of 10 runs (ratio 13). This is memorising random answers, not a warm start, so it does not separate reuse from warm start.
3. **`ms004-warm-start-versus-reuse`: refuted.** Cleaner control: pretrain B1+B2+B3 together then B4 alone. With real answers B4 took 263 steps (7.5e8 for B4 alone, pretraining 2.7e9 extra) against 500 for a fresh network. With shuffled answers the pretraining did not finish in 3,000 steps in any run and B4 then took 1,013 steps, slower than fresh. So **in this learner I find no general warm start; the speed-up comes from the earlier tasks being real**. This differs from `brackets` (b003c), where a shuffled B1 helped about half. Caveat: my shuffled pretraining covered three tasks, not one, and did not converge; a one-task shuffle might still help.
4. **`ms003-cheaper-lessons`: supported, narrowly** (prediction: compute below 0.85 of main; got a ratio of medians of 0.82, a paired median of 0.87). Lessons only on old tasks that slipped: 1.81e9, ratio to separate **0.58** (0.47 to 0.84), 10 of 10 right. Exploratory variants (all 10 of 10 right): lazy plus one old task 0.59; lazy plus doubled step size 0.61; one old task always 0.66; tests every 25 steps 0.82 (worse: stages end later); lazy plus tests every 25, 0.70. Old-task lessons stay 39 percent of the bill even when lazy, because old tasks do slip while the new one is learned.

## What I did not do

The 16-task ladder (brief step 5) is not done. The ladder's other twelve tasks use other input layouts and answer sets, so they would need a new shared layout; round five found B2 to B4 are 99 percent of the ladder bill, so I expect the 16-task ratio to follow B1 to B4, but that is an expectation, not a measurement. Memory ratios are for weights only. The ledger is mine (definitions above), not core 0.3's counter, and it uses dense counts; a different backward-pass factor than 2 would shift ratios by a few hundredths.

## How sure I am

Fairly sure the ratio is below 1 for B1 to B4 with this learner: 20 of 20 runs on two seed sets, and the ratio against the strongest separate baseline I could build (cheapest sizes, searched on a separate seed set). Less sure of the size of the saving: 0.71 and 0.74 are medians with ranges from 0.59 to 0.95, and the shared size 44 and the separate sizes were each picked from a coarse grid with flat minima (shared 44 and 64 differ by 1.5 percent). Not sure it holds for the ladder or for tasks that are not nested like B1 to B4. Unchecked: whether the baseline tests every 25 steps against shared every 10 matters; it works against the shared network, so it is conservative.

**Command that would most quickly show me wrong, accepts other seeds, about 20 seconds for ten seeds:**
`cd /local/home/cmcol/projects/adaptive-intelligence && taskset -c 0 .venv/bin/python growing_networks/work/milestone/ms_verify.py 400 401 402 403 404 405 406 407 408 409`
It prints per-seed ratios and the median; a median above 1, or any run with a task wrong, shows me wrong.

## Next

1. Ladder: put the 16 tasks in one input layout and repeat (idea logged).
2. Try a learner that takes the shared network's width as a free choice per stage (grow) so the first tasks do not pay for 44 neurons.
3. Find why the reversed order loses (old-task lessons dominate); a lesson rule that tests B4 only occasionally might fix it.

## Files

`ms.py` (learner wrappers, ledger), `ms_sweep_sep.py`, `ms_sweep_shared.py` (size choice, `ms_sweep_*.json`, logs), `ms_final.py` (ms001, ms002; rows `ms_final_rows.jsonl`), `ms_extra.py` (ms003, ms004; `ms_extra_rows.jsonl`), `ms_table.py`, `ms_table2.py`, `ms_report.py` (writes verdicts), `ms_verify.py`, `ms_register.py`, `ms_register2.py`.
