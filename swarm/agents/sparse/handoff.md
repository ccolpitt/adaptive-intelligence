# Handoff, `sparse`, round six

## Answer

With neurons that can be exactly silent and a small cost on activity, yes, each task fires only a small part of a shared network (about 8% of hidden neurons per question on the three-skill set, 5% on random tables, against 99% for tanh), and a task's firing neurons are the ones that matter. But tasks of one skill overlap only slightly more than tasks of different skills, and compute per question does not fall below that of separate networks: it is 1.8 times higher on the three-skill set (and 1.1 times on random tables), and the compute to train the shared network is about 30 times higher on the three-skill set. So the sparsity part of the one-network milestone is reached; the cost part is not.

## What was done and when

An earlier agent with this name ran everything below before the machine restart at 03:27 UTC on 13 December and wrote no handoff. All three experiments had finished and were registered with verdicts (results files complete for all 10 seeds). After the restart I took stock (`notes.md`), re-ran one headline of each on seeds not used before, and wrote this handoff. Nothing was re-run for the registered numbers.

- **Before the restart:** sp001, sp002, sp003, every number in the tables below.
- **After the restart:** the check runs on new seeds (6300 to 6302), reported at the end.

## Set-up (as the earlier agent built it, `growing_networks/work/sparse/splib.py`)

One shared network with one shared answer neuron; the task is given as an instruction (a one-hot task number reaching the hidden neurons either as a bias row or as a gate row). Private code, not network 0.3. Tasks: the three-skill set on six inputs (`structured_tasks`: logic on the first three inputs, logic on the last three, arithmetic on both; 32 tasks) and 32 random truth tables as the hard case. "Fires" means output not zero (tanh: size above 0.05). Compute counts multiplications. "Charged" counts only neurons that fire; "honest" also counts the incoming sum a ReLU neuron needs to find out it is silent. Separate networks use the smallest hidden size that learns each task, better of tanh and ReLU. "Search" cost includes failed sizes on both sides.

## sp001, ways to be silent (refuted: 9 of 10 prediction parts held; the part that failed was that the best arm's search-inclusive training compute would be below separate networks on random tables, it was 7.7 times above)

Three-skill set, medians over 10 runs (seeds 6000 to 6009). Columns: tasks kept (of 10 runs, all 32 tasks right on every question), hidden neurons, share of hidden neurons firing per question, overlap of the core (neurons firing for most questions of a task) between two tasks of the same skill and of different skills, multiplications per question (charged, honest), ratio to separate networks of charged per question, training compute, training including size search, and stored numbers.

| Arm | Kept | Hidden | Firing share | Overlap same / different | Charged / honest per question | Per question vs separate | Training vs separate (final / with search) | Memory vs separate |
|---|---|---|---|---|---|---|---|---|
| separate networks | | | | | 8.6 / 11.0 | 1 | 1 | 412 numbers |
| a, tanh | 10/10 | 16 | 0.993 | 1.00 / 1.00 | 126.7 / 128.0 | 14.2 | 169 / 34 | 1.43 |
| b, ReLU | 10/10 | 16 | 0.480 | 0.82 / 0.81 | 61.9 / 119.7 | 7.5 | 107 / 22 | 1.56 |
| c, ReLU + activity penalty | 10/10 | 32 | 0.102 | 0.19 / 0.10 | 28.7 / 227.6 | 3.5 | 44 / 19 | 3.11 |
| d, hard gate (tanh) | 10/10 | 16 | 0.905 | 0.87 / 0.87 | 115.4 / 118.5 | 12.9 | 142 / 25 | 1.39 |
| e, ReLU + gate + penalty | 10/10 | 24 | 0.080 | 0.27 / 0.20 | 15.3 / 67.4 | 1.76 | 32 / 7.7 | 2.25 |

Random tables (medians, 10 runs): tanh fires 0.990 of neurons, ReLU 0.463, ReLU + penalty 0.107 (keeps all tasks in only 7 of 10 runs), gate 0.940, arm e 0.051 (10/10 kept, 64 hidden). Arm e per question 1.12 times separate (charged) and 4.8 times (honest); training 7.7 times with search.

Reading: sparsity came from ReLU plus a penalty; the gate on its own did nothing (0.905 against 0.993). The gate plus penalty (e) was the sparsest arm that kept every task. Overlap differences between same-skill and different-skill pairs are small (0.27 against 0.20 in arm e). Separate networks are very cheap here because each six-input task needs well under one hidden neuron, so one network sized for 32 tasks cannot match them; the milestone ratio is above 1 on every measure for every arm. Memory is 2.25 times that of separate networks for arm e.

## sp002, does watching work now (supported, 4 of 4 parts, 10 runs, seeds 6100 to 6109)

On arm e (all tasks kept on 10 of 10 runs, median 24 hidden), each neuron was ranked per task by whether it fires, by a recomputed gradient probe ("fresh"), and by a stored vector ("record"), against actually switching the neuron off (it "matters" if switching it off makes 8 or more questions wrong). Score is AUC (0.5 is a coin toss, 1.0 perfect) over neuron-task pairs: all pairs / firing pairs only. Fires: 0.968 / 0.913. Stored vector: 0.880 / 0.729. Recomputed probe: 0.871 / 0.684. On tanh networks watching scored 0.51 to 0.60. So watching works once neurons can be silent: 7% of pairs matter, 23% fire, and 21% of firing pairs matter. The top-ranked neuron by firing matters 100% of the time.

## sp003, teaching in sequence (supported, 4 of 4, 10 runs, seeds 6200 to 6209)

Arm e with 48 hidden neurons, tasks taught one after another with rehearsal. All 32 tasks kept in 10 of 10 runs, with 0 failed stages. A new logic task lands inside the region of earlier tasks of the same skill (median 0.85 of its firing neurons, against 0.12 only in the other skill's region and 0.03 on new neurons), but the overlap gap, same-skill minus different-skill overlap, is only 0.019. A new skill took almost no unused neurons (0.008 against 0.76 expected by chance), so the network is full of earlier regions and reuses them. Final share firing per question 0.038. Training compute about 1.0e8 multiplications, so it was not compared with separate networks here.

## Check after the restart, on seeds not used before

- sp002 on seeds 6300 to 6302: all tasks kept 3 of 3; fires 0.977 / 0.929, stored vector at least 0.1 lower in the firing-only column; prediction parts all held. Matches.
- sp001 on seeds 6300, 6301 (2 runs): arm e firing share 0.069 (struct) and 0.046 (random), 2/2 kept on struct, 1/2 on random; per question 1.76 times separate on struct; training 19.7 times (struct, final), search-inclusive 9.9. Tanh 0.993; ReLU 0.468; ReLU + penalty 0.067 but 1 of 2 kept. Matches the headline: sparse arm e fires 5 to 8%, costs more per question than separate. Note arm e kept all tasks in only 1 of 2 random runs here, against 10 of 10 before, so "keeps all" on random tables is less sure.
- sp003 has no seed option, so it was not re-run. The numbers above for sp003 are from before the restart only.

## How sure I am

Sure of the firing shares (they repeat to within 0.03 across 22 runs) and that compute per question stays above separate networks on the three-skill set. Fairly sure that watching works (repeated on 3 new runs). Less sure that arm e keeps every random task (10 of 10, then 1 of 2). Not tested: other sizes of the penalty, tasks with more inputs, where separate networks are not nearly free, which is the case where the ratio could fall below 1. The restricted claim that overlap follows skill is weak (gaps of 0.02 to 0.07).

## Command to show me wrong

Under ten minutes, accepts other seeds: `cd /local/home/cmcol/projects/adaptive-intelligence && taskset -c 1 env OMP_NUM_THREADS=1 .venv/bin/python growing_networks/work/sparse/sp002_watching.py --seeds 6400,6401,6402` (about 90 seconds; expect all tasks kept and "fires" AUC over firing pairs at about 0.9). For the compute claim: `... sp001_arms.py --seeds 6400` (about 5 minutes; expect arm e firing share under 0.1 and per-question ratio above 1.5 on the three-skill set).

## What next

Give separate networks a harder job (tasks of 12 or more inputs) so the shared network has something to save, then ask whether arm e's per-question ratio falls below 1. Try a lower penalty to keep random tasks in all runs.
