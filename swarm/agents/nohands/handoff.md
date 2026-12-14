# 20261214 Handoff from `nohands`: which findings break the rule of no outside hands, and do the main results survive one ordinary PyTorch program

Written 14 December 2026, about 00:35 UTC, by agent `nohands` (round eleven, logical core 7 only). Every experiment named here is registered in `growing_networks/records/experiments.jsonl` with its result.

## 1. The plain answer

**Of the 85 findings, about 37 meet the rule of no outside hands in how the network answers (Part 1 of the rule), 20 break it and 25 meet it only if the owner allows a bare task number as an instruction. Almost none of them meet Part 3 in full, because every compute figure in the findings is a formula added up by the program and no running program was ever timed.** The worst breaks are the headline shared-network results: findings L5 (switching off 96% of a network, a table of on-or-off settings looked up by task number, and a saving counted but not run), K4, the ladder results B4, B6, B7, J7, L4, M4 (one answer group per task chosen by the program, plus costs charged only for the inputs a task uses) and the "reuse" results M6, N2, N4 (a per-task list of neuron blocks looked up by task name). I rebuilt the main results as one PyTorch module and one loop that meet the rule. **Three of the four results do not survive in that form**: one network keeping 32 unrelated tasks (J4) kept all of them on 7 of 10 runs, not 10 of 10, and cost about 16 times the measured time of separate networks; the four bracket tasks on one network (K1, N4, O1) were all learned on 10 of 10 runs but cost 2.1 times the measured teaching time, 5.5 times the answering count and about 1.2 times the stored numbers of separate networks; and switched-off neurons (L5) made learning fail on 10 of 10 runs when a cost was put on open gates, and skipping closed neurons was not faster in seconds. **One survives in direction**: a network grown from one neuron answers sums it never saw (0.93 of the held-back sums right with 3 neurons) when adding is within reach of one neuron, and 0 of them when the numbers are written as one-hot digits, though a fixed 64-neuron network does about as well as the grown one on the first writing, which M2 did not find.

How sure I am: see section 7. Short version: the audit is a reading of code headers plus keyword search, not a line-by-line proof; the rebuilt program is one design tuned on two seeds, so a worse number here shows the program does not reproduce the claim as built, not that the original claim is false.

## 2. The rule of no outside hands: how my program meets it, and where it does not

The program is `growing_networks/work/nohands/onenet.py` (module `OneNet`, loop `Learner`). The rule has three parts (section 0 of `wiki/Formal definitions.md`).

1. **The network answers by itself.** `OneNet.forward(x, instruction)` takes only the question `x` (the question inputs) and the instruction (a one-hot vector on `K` instruction input neurons; K is the number of instruction slots built into the network, 4 or 32 here). A hidden neuron's output is multiplied by a gate, which is 1 if `instruction @ G + gb > 0` and 0 otherwise: `G` is a set of ordinary connections from the instruction neurons to the hidden neurons. All tasks use the same answer neurons. Nothing outside looks up a task. Under `torch.no_grad()` the module skips closed neurons for real (it indexes the weight matrices).
2. **Every change in learning is a rule inside the loop**, with the work counted: choosing the next task (the one already answered best; ties go to fewer inputs), opening a new instruction's gates, practice on old tasks that the last test found wrong, tests, adding two neurons when the loss stalls, deleting neurons closed for every instruction, and trying to delete neurons weakest first and keeping a deletion only if every learned task is still fully right. The learner decides itself when a task is learned (every question right) and moves on.
3. **Ordinary framework, saving measured.** Plain PyTorch, one thread. I record the formula count (multiplications and additions, for comparison with earlier findings) and the real seconds (`time.process_time`, one core). The artifact is saved with `torch.save` and loaded into a fresh `OneNet` built from its recorded sizes; on seed 200 the reloaded copy gave bit-identical answers on all four bracket tasks and all four were still 100% right (10,801 bytes in `$KIROCREW_SCRATCH`, not in git).

**Where my program still has hands (not hidden):** the environment hands the learner the whole menu of tasks at once, and the instruction slot of each task is fixed in advance (a one-hot slot per task; a new task needs a free slot); the answer neurons are the union of all answers, fixed in advance; the learner sees each task's questions when it practises it. These are grey areas 1 to 3 below. The separate networks it is compared with are given only their own question inputs and their own answer neurons, which a person picked per task (this favours the separate side; a second comparison with all inputs and answers is in the tables as "separate given everything").

## 3. The audit, most serious first

Full audit, one row per finding (85 rows, three verdicts each, why, what would have to change, how deep I looked): `swarm/agents/nohands/audit.md`. Code that built it: `growing_networks/work/nohands/audit_gen.py`; keyword scan of every agent's code: `scan.sh`, `scan.txt`.

Seriousness 1 means a headline result rests on a break. Count of findings by seriousness: 1: 12; 2: 17; 3: 37; 4: 19.

| Finding | Which part of the rule is broken | Why, in one sentence | What would have to change |
|---|---|---|---|
| L5 | Parts 1, 2 and 3 | Per-task on-or-off gates `M[t,h]` and output weights `U[t,h]` are rows of a table indexed by task number and closed by a program (`work/router/rnet.py`); the saving was counted, not run. | Gates produced by neurons from an instruction; skip closed neurons in code and time it. |
| K4 | Part 3 | "A neuron that does not fire costs nothing" is a formula in `work/sparse/splib.py`; the numpy code still does all the arithmetic. | Time a skipped computation. |
| B4, B5, B6, B7 | Part 1 (and 3 for B7) | "The new task gets its own answer nodes" (`work/ladder/lcore.py`), chosen by the program; B7's cheaper count charges only "the path to the task's own answer nodes" that the code still computes. | One shared answer layer read through an instruction. |
| J7, L4, M4 | Part 1 and 3 | "One answer group per task" picked by the program, and costs charged only for the inputs the task uses (`work/ladder16/l16.py`). | As above, and charge what the code does. |
| M6, N2 | Part 1 | `State.tasks[name]` holds a per-task head and list of neuron blocks, looked up by task name (`work/decide/dl.py`); N2's gates are chosen by family by the program. | Gates computed by neurons from an instruction. |
| N4 | Part 1 | A new task copies neurons from "the most related old task", found by a regression outside the network that reads `st.tasks` by name. | Make the choice a gate computed by neurons, or a counted learning rule. |
| K3, E1, E2, E3 (core idea 1 and 2) | K3 breaks Part 1 (one answer group per task); E1 to E3 are grey | The rule "skip what is learned, go back only to what slipped" is a rule in the code, with tests charged (good), but it runs in the program outside the network, tests old tasks by name, and in K3 each task has its own answer group. | Put the rule in the loop of one program; this report's `Learner` is such a loop. |
| C2 (core idea 3) | Grey only | One task per network, the network answers alone; add-when-stalled and remove are rules in the code; numpy, formula compute. | Port to torch; the rule itself needs no change. |

What the core ideas look like under the rule: choosing the next task and skipping what is known, going back only to what slipped, and adding a neuron when learning stalls all ran as rules in my one loop and the loop meets the rule; the part of the findings that does not meet it is the per-task answer group and the formula costing, not the rules.

## 4. Grey areas that need a ruling from the owner

Each has two readings. My program takes the first reading in every case, and says so.

1. **The program presents tasks one at a time and says when a new one begins.** *Reading A (allowed):* this is the environment and not part of the network, like a teacher; the learner decides everything else. *Reading B (a hand):* the learner never decides for itself that "now I am being taught something new", so the whole sequence is steered from outside. My loop lets the learner choose its own next task from a menu, which sidesteps but does not answer the question.
2. **A bare task number as an instruction** (a one-hot slot per task). *A:* allowed, since it arrives on input neurons (the rule says so). *B:* a label is not a description, so the network cannot answer a task it was never given a slot for, and the number of slots is fixed before learning. Finding D6 shows a built-from-parts instruction is better.
3. **A separate set of answer neurons per task, chosen by the program** (findings B4, J7, L4, K3, M6). *A:* if the answer group is selected by the instruction through a gate, it is allowed. *B:* if the program picks it by task name, it is a table lookup outside the network and breaks the rule. I treat it as B wherever the code indexes by task name.
4. **Testing on every question to decide a task is learned.** *A:* a learning rule with counted compute, allowed. *B:* the test uses all of the task's questions, which a real learner would not have (for sums with held-back questions the test sees only the training ones, in all my runs).
5. **A tuning loop that picks a setting for the whole set of tasks** (one step size, one growth size, tuned once on spare random starts). *A:* it is design done once before the artifact exists. *B:* it is a person choosing settings by looking at results. I tuned on seeds 100 and 101 only and no setting is chosen per task; the separate-network baselines in earlier findings were tuned per task (a hand on the baseline).
6. **The separate-network baseline is given only the inputs and answer neurons of its task.** *A:* a fair baseline picks its own design. *B:* a hand picks the inputs; a network with every input pays for the unused ones, and the ratios change (brackets: learning ratio 8.8 against own-inputs separate networks, 6.1 against separate networks given everything).
7. **Numpy code with hand-written gradients (almost all work before round seven).** *A:* it is ordinary code. *B:* "PyTorch or the like" means a framework with automatic gradients and a standard save and load. I take B.
8. **Search for strategies (findings F1 to F3) is a program outside the artifact.** *A:* design work done once, counted apart. *B:* an outside hand that chooses rules case by case.
9. **Self-play, search before each move and a promotion gate in Connect Four** (G1 to G5): *A:* training machinery. *B:* the search at answering time is a program outside the network.

## 5. Do the main results survive in the one program?

Ten runs each (seeds 200 to 209), same program, same settings. Where I give a range it is the lowest and highest run. "Formula count" means multiplications and additions added up by formula (a training step is counted as 3 times the forward cost); "seconds" is measured processor time of the whole learning or answering run.

| Result | Original figure | In the one program | Does it survive? |
|---|---|---|---|
| **J4**: one network keeps 32 unrelated truth-table tasks (experiment `nh001-one-program-32-tables`) | All 32 kept on 10 of 10 runs; 10 to 40 times the compute of separate networks; 27 hidden neurons | All 32 kept on **7 of 10** runs; about 98 hidden neurons (separate networks: 160 in total); teaching costs **639 times** the separate networks by formula (range 307 to 796) and **16 times** in seconds (9 to 19); stored numbers 2.7 times; answering count 10.5 times | Not as built. Registered prediction (all 10 runs right, ratio above 2): **refuted**, because 3 runs ended with one or more tasks wrong. |
| **K1 / N4 / O1**: four bracket tasks on one network (`nh002-one-program-brackets`) | K1 0.71 (0.85 at the coordinator's check); N4 not cheaper; O1 2.64 grown | All four tasks right on **10 of 10** runs; 47 hidden neurons (separate: 58 in total); learning ratio by formula **8.8** (5.7 to 11.7), against separate networks given everything **6.1**; by seconds **2.1** (1.7 to 2.4); answering ratio by formula **5.5** and by seconds 5.6 (small batch) to 13 (big batch); memory ratio **1.19** (own inputs) or **0.86** (separate given everything). Questions to answer before dearer teaching is repaid: **never**, because answering is also dearer | Task-keeping survives. Cheapness does not: N4 and O1 (not cheaper) are confirmed, K1's 0.71 is not. Prediction: **supported** (it said above 2, above 1). |
| **M2**: grown from small answers unseen sums (`nh003-grown-from-small-sums`) | Sums grown from one neuron 0.35 to 0.46 of held-back questions right (large network 0.03 to 0.05) | Numbers as scalars: grown (3 neurons, median) **0.93** (0.86 to 1.00); a fixed 64-neuron network **0.90**. One-hot digits: grown **0.0** (0 to 0.05); 64 neurons **0.0** | Direction survives (rule within reach: found; none: not found). The claim that a large network only memorises does not appear on scalar numbers. Prediction: **supported**. Different task writing from M2's, so figures are not comparable. |
| **L5**: switched-off neurons, saving measured (`nh004-silent-neurons-timed`) | A task leaves 4% open; 1.23 times per question compared with separate networks; a saving counted on paper | A cost on open gates (0.02) made **0 of 10** runs learn every task. At cost 0 (the J4 runs) a task leaves **39%** open; skipping closed neurons took **1.14 times** the seconds of computing all neurons on big batches and **1.9 times** on small ones; the shared network answered **3.6 to 33 times** slower than separate networks | Does not survive. Prediction (at most half open and skipping under 0.8 of the seconds): **refuted** on the second part. |

Two things to read these with. First, **the formula count and the stopwatch disagree**: for J4 the formula says 639 times and the stopwatch says 16 times. Separate networks for a 5-input table are so small that the cost of calling Python dominates their time, so the formula count overstates the gap and the stopwatch understates it. Neither is "the" ratio; the owner's Part 3 asks for the stopwatch, and the earlier findings only have the formula. Second, my learner is a first design: pruning every task made some runs fail (so I prune every 4th task), and a weight-decay or gate cost was not made to work. A better-tuned learner may do better on J4 and L5. What the experiment shows is that the original claims do not carry over automatically once the outside hands are removed.

Pilots and settings (not reported as results): `growing_networks/work/nohands/tune*.log`, `pilot_*`. Raw rows: `rows_e1.json` to `rows_e4.json`; summaries: `results_e*.json`. Note: `onenet.py` gained one setting (`reuse_open`, default unchanged) after the e1 to e3 runs had started; the default behaviour is the same.

## 6. Checklist: does an experiment meet the rule of no outside hands (five minutes)

Answer yes or no from the experiment's code and write-up. Any "no" in 1 to 6 breaks the rule; 7 to 10 break Part 3 (framework and measured saving).

1. Is the task named to the network only by values on its input neurons (a one-hot slot, a description, nothing at all if there is one task)?
2. Does the answer neuron set (or head) used to answer a question come from the network's own connections, not from the code looking up the task's name or number?
3. Is every neuron that is switched off, for a task, switched off by a connection from another neuron (a gate), and not by a mask or table that the code builds or picks?
4. Is every structure change while learning (add, remove, lock, open a gate, choose what to practise) a rule written in the code that runs by itself, with its compute counted?
5. Is every setting (step size, growth size, thresholds) the same for all tasks, fixed before the run, or chosen by a rule inside the system (not per task by a person or a sweep)?
6. Does the learner decide for itself when a task is learned and when to move on (or has the owner ruled that the program may say when a task starts)?
7. Is it ordinary framework code (PyTorch, with automatic gradients), with the trained artifact saved and reloaded by the standard tools?
8. After reload, does the artifact answer every task with nothing attached except the question and the instruction (check: outputs bit-identical, accuracy unchanged)?
9. Is every claimed saving from silent neurons or unused inputs shown in seconds by a running program, not only counted by a formula?
10. If separate networks are the comparison: are they given the same rules (grown from small, same warm-up, same removal), and is it said whether a person picked their inputs or sizes?

## 7. How sure I am

- **Audit: fair to thin.** I read each finding's text and the opening description of its code and searched the code for task look-ups, per-task tables, `silence=` and "costs nothing" formulas. I did not step through every line of every experiment. Rows marked "read the finding text and code headers only" (games, perception, hearing, language, world model) are thinner. A break I did not find is possible; a break I named on the ladder, decide and router code I did see in the code.
- **One-program results: fair.** Ten runs each, new random starts, registered before they ran, one design. The predictions were written after two pilot seeds, so verdicts are weak evidence and the numbers are what count. The J4 shortfall (7 of 10) and the failure of the gate cost may come from my learner and not from the idea.
- **What I did not do:** a version of the program where sharing can actually help (a reuse rule like finding O1's quick test), the whole 16-task ladder, a larger network where timing is not swamped by call overhead, a second comparison that ran separate networks with all inputs for answering seconds.

## 8. The command that would show this wrong (under ten minutes, other random starts, overwrites nothing registered)

```
cd /local/home/cmcol/projects/adaptive-intelligence && NH_TAG=_check growing_networks/work/nohands/t.sh nh_exp.py e2 300,301,302
```

It runs the four-bracket experiment on three new random starts in about 20 seconds and writes `rows_e2_check.json`. It would show me wrong if any run fails to learn all four tasks, or if the learning ratio (shared `ledger` divided by `sep_ledger` in that file) falls below 2. On seeds 300 to 302 it gave 7.0, 8.3 and 9.0 and all tasks right. The same command with `e1` and seeds `300,301,302` takes about 3 minutes and tests the 7-of-10 result for the 32 tasks.

## 9. What I would do next

1. Add a reuse rule (a quick test: does the new task already look easy on an existing group of neurons) to the one program and re-run J4 and the brackets, since without sharing the program is just separate networks sharing a hard-to-train gate.
2. Get the gate cost to work (a ramp, or a cost only on gates after the task is learned) and time skipping on a network big enough that Python call overhead is small.
3. Ask the owner for rulings 1, 2 and 3 in section 4; they decide how many findings are rows of "met" rather than "grey".
