# Handoff, `router`, round seven

## Answer

Partly. The task can switch off most of a shared network before anything is computed: with a hard gate per task and neuron, closed by prune-and-retrain, each task keeps only about 8.5 to 9 of 256 neurons open (3.3 to 3.6%), with all 24 tasks right on every run. But the shared network still does more multiplications per question than separate networks: 1.23 times as many on 10 seeds not used for tuning (0 of 10 runs below 1). Training compute, counting separate networks' size search, is below separate networks (0.60 times, 10 of 10 below 1); counting only the final run of each separate network it is far above (7.2 times).

The reason it stops near 1 is plain. After pruning, a task uses about as many neurons as its own separate network needs (a median 9.2 against 7.5 on the test seeds), each costing the same 9 multiplications, so per question the two cannot differ much. A shared network could only go below if one neuron's sum served several tasks, and in the pruned network it mostly does not: the 24 tasks use 145 of the 256 neurons between them, about 1.4 tasks per used neuron.

## The set-up

**Tasks** (`growing_networks/work/router/tasks2.py`). Eight input bits, read as two four-bit numbers a and b; all 256 questions; a task is right when every answer has the right sign. Three skills of eight tasks:
- product residues: (a times b) mod m is at least k, for eight pairs (m, k);
- sum residues: (a plus b) mod m is at least k, for eight pairs;
- parity: an odd number of ones among six or seven chosen bits, for eight choices of bits.

Each task has an instruction of 14 numbers: the skill (three numbers), then either m (one of five) and k (a thermometer of six), or which bits count (eight numbers).

**Separate networks** (`rlib.py`, `separate_search`). One hidden layer per task, no direct input-to-answer path. The smallest hidden size in the grid 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 24 that learns the task within 3 restarts of 3,000 steps. Every try is charged.

**Shared network** (`rnet.py`). One hidden layer of tanh neurons. Every task shares the incoming weights. Each task has its own bias on each neuron (an addition, no multiplication), its own outgoing weight per neuron, its own answer bias, and a hard 0/1 gate per neuron. A neuron whose gate is 0 for the task is skipped: its sum is not computed and its outgoing weight is not used.

**Compute.** Compute counts multiplications on one ledger for both sides. An open neuron costs 9 per question (8 incoming, 1 outgoing). A closed neuron costs 0. Each answer adds 1. A training step costs 3 times a forward pass over the rows trained, plus one forward pass at each accuracy check (every 10 steps). Reading a stored gate bit is counted as free. The gate table is K times H bits of memory.

**Memory.** Memory counts the numbers stored after training. A separate network of H neurons stores 10H + 1. The shared network stores 9 per neuron that any task uses, plus 2 per open gate, plus 24 answer biases.

## Results

### r001, separate networks (supported; tuning seeds 0, 1, 2)

All 24 tasks were learned on every seed. Median hidden size per task: 7 (range 3 to 10); 11 to 13 of the 24 tasks need 8 or more. Mean per question: 62 multiplications. Training per seed: 2.7e9 to 3.3e9 multiplications for the final successful runs, and 1.6e11 including the size search. Memory: about 1,650 numbers. The winning activation and learning rate per task were kept for r003.

### r002, ways to close the gate (refuted on one of six parts; seeds 0, 1, 2)

The table gives medians over 3 seeds. "Open" is the mean number of open gates per task. "Kept" is the number of seeds on which all 24 tasks were right. "Overlap" is the Jaccard overlap of open-gate sets, for two tasks of one skill and for two tasks of different skills. The per-question ratio is against 62 multiplications for separate networks.

| Method | Neurons | Kept | Open per task (share) | Per question (vs separate) | Training, 1e10 multiplications (vs separate final 0.30 / with search 16) | Memory (vs 1,650) | Overlap same / different |
|---|---|---|---|---|---|---|---|
| all open (control) | 64 | 3/3 | 64 (100%) | 577 (9.3) | 0.14 | 1.0 / 0.009 | 1.00 / 1.00 |
| L1 cost on outgoing weights, then harden | 64 | 1/3 | 19.4 (30%) | 175 (2.8) | 2.5 | 0.93 | 0.22 / 0.16 |
| L1 cost, then harden | 128 | 2/3 | 15.6 (12%) | 142 (2.3) | 3.5 | 1.18 | 0.12 / 0.035 |
| prune-and-retrain | 64 | 3/3 | 13.3 (21%) | 121 (1.95) | 3.8 | 0.74 | 0.16 / 0.10 |
| prune-and-retrain | 128 | 3/3 | 9.6 (7.5%) | 88 (1.41) | 2.5 | 0.95 | 0.067 / 0.023 |
| prune-and-retrain | 256 | 3/3 | 8.5 (3.3%) | 77.5 (1.25) | 2.5 | 1.05 | 0.043 / 0.006 |

How the two closing methods work:
- **L1 cost then harden.** Train with every gate open. Then train 1,500 more steps with a cost of 0.01 times the sum of the absolute outgoing weights of the open gates. The cost applies only to tasks that are already right. Then close every gate whose mean contribution is below 5% of the task's largest, and fine-tune.
- **Prune-and-retrain.** Train with every gate open. Then repeat: close the 20% least useful open gates of every task, where usefulness is the mean absolute contribution to the answer. Fine-tune for up to 1,500 steps. Reopen the gates of any task that is still wrong, and leave that task alone from then on. If the whole round fails, restore it and halve the share closed.

A soft gate trained straight through a threshold, with a cost on open gates, did not work in the round-six style network with only a shared outgoing weight (it closed everything or nothing in pilots). That is why each task has its own outgoing weight here.

The part that failed: prune-and-retrain at 64 neurons was predicted to leave fewer than 0.6 times the open gates of the L1 method. It left 0.69 times. The parts that held: prune at 64 leaves at most 30% open, prune at 128 leaves at most 12%, all tasks were kept, per question at 128 neurons is under 2 times separate, and same-skill overlap is at least twice different-skill overlap.

The best size is at the edge of the grid (256). The trend is flattening, from 13.3 to 9.6 to 8.5 open per task, so 512 might give about 8 and a per-question ratio of about 1.2 against r001's separate networks. It was not run, for lack of time.

### r003, milestone ratio on 10 seeds not used for tuning (refuted on two of four parts; seeds 100 to 109)

The shared side was prune-and-retrain with 256 neurons and learning rate 0.03, all chosen on seeds 0 to 2. The separate side used, for each task, the activation and learning rate that won most often in r001.

Medians over the 10 test seeds, with the range in brackets. All 24 tasks were right on 10 of 10 runs on both sides.

| Measure | Shared, prune-and-retrain, 256 neurons | 24 separate networks | Ratio, shared to separate | Runs below 1 |
|---|---|---|---|---|
| Open neurons per task (shared) or hidden neurons per task (separate) | 9.15 (8.4 to 9.8) | 7.52 (6.9 to 7.8) | | |
| Multiplications per question | 83.3 (76.8 to 88.8) | 68.7 (63.2 to 71.1) | 1.23 (1.10 to 1.35) | 0 of 10 |
| Training, final runs only | 2.6e10 | 3.7e9 | 7.2 (4.9 to 10.5) | 0 of 10 |
| Training, including the separate side's size search and restarts | 2.6e10 | 4.4e10 | 0.60 (0.52 to 0.66) | 10 of 10 |

Same-skill overlap of open gates was 0.039 against 0.006 for different skills, about 6.5 times.

Verdict: refuted. The parts that held were all tasks kept, and the with-search training ratio below 1. The parts that failed were per question below 1 and final training below 1. The shared side's training figure does not include its own tuning runs on seeds 0 to 2. Neither does the separate side's, apart from the per-seed size search, which is part of how separate networks are defined here.

On these seeds separate networks need a mean of 7.52 hidden neurons. That is more than the 6.75 of r001, because r001 picked the best of four settings per task on each seed, at four times the search cost. Against r001's 62 multiplications per question, the shared network's 83.3 would be 1.34 times.

### r004, the gate from an instruction (refuted on one of four parts; seeds 0 to 4, 18 tasks trained, 6 held back, 2 per skill)

Every per-task number comes from the instruction through learned linear maps: the gate logits, the biases, the outgoing weights and the answer bias. The gate is hard, trained straight through a sigmoid. A cost of 0.01 times the soft count of open gates applies only to tasks already right.

| Neurons | Trained tasks right (median, of 18) | Open per trained task | Gate cost per question | Per question | Held-back accuracy | Held-back fully right | Copy nearest instruction | Majority of skill |
|---|---|---|---|---|---|---|---|---|
| 64 | 15 (refuted part: predicted 18) | 10.3 | 4.7 | 98 | 0.63 | 0 of 6, every seed | 0.73 | 0.56 |
| 128 | 18 (4 of 5 seeds) | 8.8 | 8.0 | 88 | 0.63 | 0 of 6, every seed | 0.73 | 0.56 |

The gate cost is paid once per task: 14 times H multiplications for the gate logits, plus 14 per open neuron for its bias and its outgoing weight. Spread over the task's 256 questions, that is the "gate cost per question" column. On the trained tasks the instruction gate is about as sparse as prune-and-retrain (8.8 against 9.6 open at 128 neurons), and it gets there in one training run of about 1.2e10 multiplications, half of what prune-and-retrain costs. Held-back tasks get a gate (6 to 11 open) but are not answered. Their accuracy is below simply copying the trained task with the nearest instruction. Residue thresholds and bit masks are not linear in this instruction code, so this says little about instructions in general.

### Regions and skills (step 4)

Regions follow skills now, without any extra pressure. In r002, at 128 neurons, tasks of one skill share 6.7% of their open neurons and tasks of different skills share 2.3% (3 times). At 256 neurons the figures are 4.3% and 0.6% (7 to 9 times). Round six found 27% against 20%. The difference is that here the skills need different features, whereas round six's tiny tasks could share anything. Because regions already follow skills, I did not try a cost on the number of neurons a skill uses. Both overlaps are small in absolute terms, so a skill's tasks still mostly use their own neurons.

### r005, taught one after another (refuted on two of four parts; seeds 0, 1, 2; 128 neurons)

Stage A teaches the 16 residue tasks. Stage B teaches the 8 parity tasks with no lessons on old tasks. Afterwards, the tasks that slipped get lessons together with the new tasks, for up to 3,000 steps.

| Arm | Old tasks right after stage B (of 16) | New tasks right (of 8) | Lesson compute | All right after lessons (of 24) | Total training compute |
|---|---|---|---|---|---|
| all gates open | 0, 0, 0 | 8 | 6.6e8 | 24 | 2.0e9 |
| gates closed by prune | 0, 0, 0 | 8 | 5.9e9 | 20, 15, 12 | 2.9e10 |
| gates closed, plus incoming weights of old tasks' open neurons frozen | 16, 16, 16 | 8 | 0 | 24 | 2.4e10 |

Closing gates alone protects nothing. The new tasks still change the shared incoming weights of the neurons old tasks use. Freezing those weights keeps every old task at no lesson cost. New tasks can still read the frozen neurons, and they learn with about 17 open neurons each, against 14 without freezing. The all-open network is the cheapest to train, because 128 open neurons with per-task outgoing weights learn in a few dozen steps. It pays for that per question: 1,153 multiplications against about 100.

## How sure I am

- **Sure:** gates close to 3 to 8% open with every task right. This held on 13 runs at 128 and 256 neurons.
- **Fairly sure:** per question stays a little above separate networks. On 10 test seeds it was 1.10 to 1.35, with 0 of 10 below 1. The argument for why matches the measurements: open count per task is close to separate size.
- **Less sure:** the training-with-search ratio. It depends on how wide the separate size grid is, and the shared side's own tuning runs are not charged.
- **Weak:** anything about held-back tasks. One instruction code was tried, on tasks hard to interpolate.
- **Not tested:** 512 neurons, and a cost on skills.

## Command to show me wrong

Under ten minutes, any seed:

```
cd /local/home/cmcol/projects/adaptive-intelligence && taskset -c 2 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python growing_networks/work/router/r003_ratio.py prune 256 200 --dry
```

This takes about 6 minutes for one seed, and accepts any comma-separated list of seeds. Expect all 24 tasks kept, about 9 open per task, a per-question ratio between 1.1 and 1.35, and a with-search training ratio of about 0.6. A ratio below 1 would show me wrong.

## What next

1. **A neuron whose sum is shared by tasks with different thresholds** (idea i212). This is the one change I can see that makes per-question compute fall below separate networks.
2. **Freezing old tasks' incoming weights** (i213), on the 16-task ladder, where lessons dominate cost.
3. **Grow per task instead of pruning a wide network** (i214), and remove the 111 neurons no task uses.

## Files

All code is in `growing_networks/work/router/`:
- `rlib.py`: inputs, ledger, separate networks.
- `tasks2.py`: the task set.
- `rnet.py`: the shared gated network and the closing methods.
- `rinst.py`: the gate from an instruction.
- Experiment scripts: `r001_separate.py` to `r005_sequence.py`.
- Per-run rows: `r00N_rows*.json`. Logs: `r00N.log`.
- Pilots: `pilot*.py`, `dbg*.py`.

No weights were saved. Nothing is left running.
