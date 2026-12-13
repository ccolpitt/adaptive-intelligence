# Handoff from `ladder`, round five (23:19 to about 01:30 UTC, 2026-12-12/13, logical core 4)

## The plain answer to the question in the box

**Can the 16-task ladder be climbed for less compute than 16 separate networks, by making each task touch only the neurons it needs?**
**No, not in anything I built.** The best rule I found, keeping only the 8 earlier neurons with the largest attribution for each new task (chosen after a 300-step pilot, on three runs), costs a median of **1.61 times** the compute of 16 separate networks on 10 fresh runs (the 10 runs ranged from 1.16 to 2.06; none was below 1). The round-four rule (every task reads every earlier neuron) costs **2.22 times** (range 1.67 to 3.37). If a frozen neuron's output is kept instead of recomputed at every step, the figures become 1.46 and 1.86. There is no task after which the running total of the climb drops below the running total of separate networks and stays there: in the table below the running ratio is below 1 only through 'different' (0.60) and is above 1 from the three-term logic task ('expr3', 1.51) on, ending at 1.61. Task by task the climb is cheaper than alone only for 'not', 'and', 'different' and B1 (B1 costs 0.30 times as much).

What the climb does save: **hidden neurons**. With cross-entropy loss the climb ends with a median of 30 hidden neurons (all-reading) or 36 (8-neuron rule), against 57 for the 16 separate networks added up, and against 99 in round four (squared-error loss). Memory is about even (1.13 times the separate networks' stored numbers for the 8-neuron rule, 1.23 for all-reading).

**Why there is no break-even.** The three big bracket tasks (B2, B3, B4) account for **99 percent** of the compute in every arm (climb: 98.8 to 99.2 percent; separate networks: 98.6 percent). They take about 8,000 training steps each whether or not earlier neurons exist (median steps for B2, B3, B4: separate networks 8,213, 8,022, 8,565; climb with the 8-neuron rule 8,240, 8,739, 8,642; climb reading everything 8,556, 8,125, 10,069). Reuse cuts the new neurons a little (separate: 11, 19, 13; climb reading everything: 9, 9, 4) but not the steps, and each new neuron in the climb has more connections (it also reads earlier neurons), so every step is dearer. The small tasks where reuse genuinely helps ('different' and B1) are a rounding error in the total.

## Break-even curve (rule: 8 most attributable earlier neurons per task, answer neurons and new neurons; 10 runs, seeds 200 to 209)

Compute P (defined below) in millions of multiply-adds, median over the 10 runs. "Alone" = 16 separate networks, in each run the cheaper of two ways of teaching each (new neurons reading inputs only, or also reading the task's own earlier new neurons). "Running" = total up to and including that task, climb divided by alone. "Running, cached" keeps frozen neurons' outputs instead of recomputing them.

| task | climb, this task | alone, this task | ratio this task | running, climb / alone | running, cached | hidden neurons after the task (climb) |
|---|---|---|---|---|---|---|
| copy | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 0 |
| not | 0.00 | 0.00 | 0.68 | 0.69 | 0.69 | 0 |
| and | 0.00 | 0.00 | 0.64 | 0.64 | 0.64 | 0 |
| or | 0.00 | 0.00 | 1.23 | 1.02 | 1.02 | 0 |
| same | 0.01 | 0.01 | 1.00 | 0.99 | 0.99 | 1 |
| different | 0.00 | 0.01 | 0.15 | 0.60 | 0.60 | 1 |
| expr3 | 0.13 | 0.08 | 1.63 | 1.51 | 1.36 | 1 |
| equal | 2.78 | 1.90 | 1.27 | 1.28 | 1.27 | 2 |
| less | 0.69 | 0.74 | 1.06 | 1.29 | 1.21 | 2 |
| one_more | 8.08 | 5.38 | 1.96 | 1.71 | 1.44 | 4 |
| add | 6.24 | 5.20 | 1.12 | 1.34 | 1.16 | 5 |
| calc | 118.69 | 72.21 | 1.51 | 1.43 | 1.34 | 8 |
| B1 | 6.82 | 22.72 | 0.30 | 1.24 | 1.16 | 8 |
| B2 | 2133.80 | 1297.36 | 1.60 | 1.59 | 1.50 | 16 |
| B3 | 6039.19 | 3690.39 | 1.62 | 1.57 | 1.46 | 28 |
| B4 | 4099.98 | 2371.40 | 1.77 | 1.61 | 1.46 | 36 |

(The same table with the other arms: `growing_networks/work/ladder/l6_table.md`. Median of ratios is not the ratio of medians, so columns do not divide exactly.)

## The command to re-run to check me

```
cd /local/home/cmcol/projects/adaptive-intelligence
taskset -c 4 .venv/bin/python growing_networks/work/ladder/l6_run.py 400,401,402 climbc:8:8 alone:flat:ce:20000 alone:deep:ce:20000
.venv/bin/python growing_networks/work/ladder/l6_collect.py 400,401,402 climb:8:8
```
That runs three fresh seeds of the headline arm and its control (about 8 minutes on one core) and prints the compute ratio; I expect a median between 1.2 and 2.0 and every ratio above 1. The headline table comes from `.venv/bin/python growing_networks/work/ladder/l6_collect.py 200,201,202,203,204,205,206,207,208,209 climb:8:8 climb:all:all --curve`. A median ratio below 1 on these seeds would show me wrong.

## What I measured (all runs: binary numbers, cross-entropy, one thread, core 4)

**Compute and memory definitions (the same for every arm).** Compute **P**: one multiply-add per connection whose source value is not zero, for each question, counting only the neurons that lie on a path to the asked task's answer neurons; a training step also pays a backward pass of 2 multiply-adds per trainable connection. Round four's measure B also charged earlier neurons the task does not read; P does not, so a cut read really saves. The 300-step pilot is counted. Re-testing earlier tasks is not charged (frozen neurons, and earlier answer neurons never read later neurons, so they cannot change; I check all 16 at the end of every run). **Pc**: as P, but a frozen neuron's own input connections are paid once per task, not once per step (its outputs are kept). The kept outputs cost memory: **cache numbers** = questions of the task times frozen neurons needed (median over runs of the largest task: 5,265 numbers for the 8-neuron rule, 11,232 reading everything, against a network of about 2,500 stored numbers; kept only while the task is being learned). Memory = connections that exist + one bias per neuron. Combined = 0.6 times compute ratio + 0.4 times memory ratio against the separate networks.

**Step 1, cross-entropy (experiment `l006-ce-climb`, supported; 10 runs, seeds 200 to 209).** Cross-entropy changes the climb a great deal. Same rule as round four (every new neuron and answer neuron reads all earlier neurons), but the loss is cross-entropy instead of squared error: the network ends with a median of **30 hidden neurons (round four, 7 runs of squared error: 99)** and all 16 tasks are kept in all 10 runs. Bracket tasks add 9, 9 and 4 neurons (squared error: 83 for the three). It also makes the 16 separate networks much cheaper (57 hidden neurons in all, round four 322), so the climb-to-separate compute ratio is 2.22 and not lower than round four's 2.4 to 2.7. Caveat: the step cap for small tasks was 6,000 in round four; the calculator task needs about 4,000 to 6,000 steps under cross-entropy and hit the cap in 1 of 10 climbs (seed 201) and 5 of 10 separate-network runs (flat arm). I re-ran those with a 20,000-step cap (arm names `climbc:`, `alone:*:ce:20000`); the separate-network compute barely changes because calc is 1 percent of it. A run that never reaches the cap is identical under both caps, so I replaced only run 201.

**Step 2, choosing what to read (grid on 3 fresh runs, seeds 300 to 302, then the 10-run headline on seeds 200 to 209; experiment `l007-pilot-keep-best`, refuted: median compute ratio 1.61, prediction was below 1.0; tasks kept 16 in 10 of 10 runs).** Compute ratio P / alone, median of 3 runs (first number = answer neurons keep, second = new hidden neurons keep; "all" = no cut): all/all 1.91; 8/8 **1.43**; 16/16 1.79; 32/32 1.59; mass/mass 1.93 (one calc failure); answer neurons only: 8/all 1.58, 16/all 1.64, mass/all 2.23; new neurons only: all/8 2.13, all/16 1.85, all/mass 1.90. ("mass" = the fewest earlier neurons carrying 90 percent of the attribution, at least 2.) **Reading result: cutting the answer neurons' reads helps; cutting only the new neurons' reads does not; cutting both to 8 helps most.** 3 runs is thin: neighbouring rules (16/all 1.64, 32/32 1.59, 8/8 1.43) are inside the run-to-run spread, so I do not claim 8 beats 32. A further variant, "new neurons may not read the task's own earlier new neurons" (`climbn:`), was no better on 10 runs (1.80). K = 4 on 3 runs: 1.42, the same as 8. On 10 runs the compute ratio for the 8-neuron rule is 1.61 (1.46 cached), memory ratio 1.13, combined 1.41; for all-reading 2.22, 1.86, 1.23, 1.82.

**Step 3, cached frozen outputs.** Pc over P: all-reading 1.86 against 2.22 (saves 16 percent); 8-neuron rule 1.46 against 1.61 (saves 9 percent). Once reads are cut there is less to save, as the brief expected. Cost: the cache numbers above.

**Step 5, shared outputs (experiment `l008-shared-outputs-ladder`, supported; 10 runs, seeds 200 to 209; code `l6shared.py`).** One yes/no output neuron and one number output of 14 neurons (values -4 to 9) serve all 16 tasks. Each task has a learned row of gate numbers (one per hidden neuron and per input): a neuron's contribution is its activation times tanh of its gate times its output weight, so a task can switch a neuron off or flip its sign. The task is named by a **free label** (a learned gate row per task), not a structured instruction, because the ladder's tasks are not built from shared parts. A task's output weights from a neuron are created by the first task of that kind (yes/no or number) that reads it and then frozen; later tasks of that kind can only gate them; new hidden neurons belong to their task. **All 16 tasks were kept in all 10 runs.** Compared with answer neurons per task (both reading everything, cross-entropy, 10 runs): hidden neurons 42 against 30; training steps 34,318 against 38,958; compute P 1.98 against 2.22 times the separate networks (cached 1.51 against 1.86); memory 1.13 against 1.23 times (the shared network stores one set of output weights); combined 1.63 against 1.82. So the fixed-outputs requirement costs 12 more hidden neurons and gives back a little compute and memory. With the 8-neuron rule on 3 runs: 57 hidden neurons against 38, P ratio 1.42 against 1.43. Not tested: mixed lessons (the combine agent's job), and the number output is tested only on the six number tasks (add, calc, B1 to B4).

**Step 6, what the bracket tasks have in common (experiment `l009-bracket-common-core`, supported; 5 runs, seeds 200 to 204; `l6_overlap.py`).** A neuron is *depended on* by a task when setting its output to zero makes at least one question wrong (one neuron at a time). Median over 5 runs of 30 hidden neurons: B4 depends on **30 (all of them)**, B3 on 26, B2 on 17, B1 on 8; every neuron B3 depends on is one B4 depends on (26 of 26), every neuron B2 depends on is also one B3 depends on (17 of 17), and the 8 neurons built before B2 are depended on by all four. So the dependence sets are nested, B1's inside B2's inside B3's inside B4's: the share of B4's neurons that B3 also depends on is 0.87, B2's share 0.57. B4 reuses everything and adds only 4 neurons of its own.

## Terms I used (for the glossary)
- **Pilot**: the first 300 training steps of a new task, with every earlier neuron connected, used only to measure attribution.
- **Keep rule 8/8**: after the pilot, the task's answer neurons keep their connection to the 8 earlier neurons with the largest attribution (cut the others), and its new hidden neurons may read those same 8. **mass**: the fewest neurons carrying 90 percent of the attribution.
- **Compute P, Pc, cache numbers, alone control**: defined above.
- **Shared outputs with a signed gate**: as in step 5 (round four's `s001`).
- **Depended on**: the single-neuron cut test above.

## How sure I am, and what to distrust
- The headline ratio (1.61) is a median of 10 runs ranging 1.16 to 2.06. That no rule gets below 1 on average is firm; the ordering of rules with ratios 1.4 to 1.8 is not (3 runs each in the grid).
- The control "alone" uses the cheaper of two ways per run and a 20,000-step cap; it is a strong control. Against the weaker flat-only control the ratio would be about the same (flat 8,276 against deep 9,077 million: the flat arm is nearly always the cheaper).
- Compute is an operation count in my accounting, not a measured time. The backward-pass cost (2 multiply-adds per trainable connection) is an approximation; the order of arms does not depend on it, the ratios would move by a few tenths.
- The registered selection rule for the headline ("lowest ratio among rules that kept all 16 on seeds 300 to 302") picked climb:8:8; `climbn:8:8` had been excluded because it hit the old calc cap. I disclosed the cap change above.
- Seed 200 of the climb was run once as a code test before l006 and l008 were registered (noted in the records).
- Single-neuron cuts understate dependence (redundant pairs), but here they already find B4 depending on every neuron, so the nesting result stands.

## What I would do next (idea log: i183, i184, i185)
1. i183: the three big bracket tasks need about 8,000 steps whatever the network; try a step rule or warm start that cuts those steps, since steps are where the compute is.
2. i184: since B4 depends on everything and the sets are nested, build the bracket trunk once (teach B4 first, then B2 and B3 as cuts with only their own gate row).
3. i185: charge the climb only for neurons a task depends on after training, with cached frozen outputs; expect 1.3, not below 1.
4. Combine shared outputs with mixed lessons and a fixed hidden size (the combine agent's area).

## Files
Code: `growing_networks/work/ladder/l6core.py` (cross-entropy, pilot, keep rules, compute P), `l6shared.py` (shared outputs), `l6_run.py` (runner), `l6_collect.py` (tables, `--curve`), `l6_overlap.py` (step 6), `l6_register.py`, `l6_report.py` (writes the four outcomes into the record), `l6_chain*.sh` (the queues I ran). Data: `l6_results.json`, `l6_overlap.json`, `l6_table.md`. Round-four files untouched. Nothing is running.
