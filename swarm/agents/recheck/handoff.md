# 20261216 Handoff from `recheck`: six older findings rebuilt in the one program

Written 16 December 2026 by agent `recheck` (round thirteen, logical core 9 only, seeds 13700 to 13789 used, 13790 as the only pilot).
Nine experiments, rc01 to rc09, are registered in `growing_networks/records/experiments.jsonl` before they ran, and each has a result and a verdict there.
Code and rows: `growing_networks/work/recheck/` (`rc.py` runs, `rcop.py` is a copy of `oneprogram/op.py` with two knobs added, `report.py` makes the tables,
`tables.md` holds every table, `rows_*.json` hold every run). No weight file is kept. Nothing outside my two folders was changed. Nothing is running.

## 1. The plain answer

**Of the six older findings, none holds in full when rebuilt in the one program.** Two (K1 and L4: one network learning nested tasks for less compute than separate
networks) do not hold at all: the one network cost more than separate networks on 20 of 20 runs, however the two sides were set up. Three hold in part (K3 choosing the
next task, E1 going back only to slipped tasks, M2 small grown networks answering held-back sums), and one holds in part and then fails at its sharpest claim
(C2: growing when stuck works, but removing the idle neurons afterwards reached the smallest network on fewer than half of the runs, not on every run).

The two labels below are the owner's. "Wrong" means a check I ran showed the number false; "assumption" means the original rested on something that does not hold in this
program and more investigation is needed.

## 2. What was designed and what was found

**Designed (by me, not found):** the arms of each rebuild, the choice of which separate networks to compare with, and the predictions. **Found:** every number in section 3.
The program is `rcop.py` (the one program of finding Q3, one `torch.nn.Module`, one loop). In every rebuild the task reaches the network only as its written sentence
(word counts on instruction neurons), and every task answers on the same shared answer neurons, one per answer word.
"Faithful" arms copy the older design: the instruction is plain extra input, every hidden neuron is always open to every task, tasks are taught in menu order (easy to hard),
and a task is taught again only when it has slipped (some question wrong). "Full" is the one program as built (quick test of when to share, own choice of order, switches).
**Separate networks** ("sep") are one network per task trained by the same learner (same step size, same growth rule, start 4 neurons), given only the input positions and
answer neurons its task uses (a person's choice that favours them). "sep_all" is the same but given every input position and every answer neuron of the menu.
**Learning compute ratio** = learning compute of the one network divided by that of all separate networks together; below 1 is good for the one network. Two versions: by formula
(multiply-adds counted from the code, all hidden neurons computed in training) and in measured seconds (`time.process_time`, one core; core 9 was shared with another agent, so seconds are noisy by about 10 to 20 percent).
**Exposures to learn** = showings of a question with its answer. **Memory ratio** = stored numbers of the one network divided by those of the separate networks.

## 3. The tables

All ratios are medians over the runs, with the lowest and highest in brackets. Full tables, with the other measures, are in `growing_networks/work/recheck/tables.md`.

### 3.1 K1 (four bracket tasks; rc01; ten runs, seeds 13700 to 13709)

K1 claimed: one network taught the four nested bracket tasks in turn costs 0.71 to 0.85 times four separate networks, with a memory ratio of 0.25.

| Arm | Runs on which every task was learned (of 10) | Learning compute ratio by formula | Learning compute ratio in seconds | Exposure ratio | Memory ratio |
|---|---|---|---|---|---|
| faithful (K1's design) | 10 | 6.7 (5.1 to 9.2) | 1.40 (1.13 to 1.75) | 1.57 (1.20 to 1.88) | 1.57 (1.35 to 2.10) |
| faithful, old weights at the full step | 10 | 8.2 (5.5 to 13.4) | 1.28 (1.09 to 1.77) | 1.65 (1.35 to 2.25) | 1.80 (1.44 to 2.10) |
| faithful, taught B4 first | 10 | 9.5 (5.9 to 12.4) | 1.55 (1.20 to 1.77) | 1.93 (1.53 to 2.30) | 2.12 (1.73 to 2.68) |
| full one program | 10 | 3.5 (3.0 to 5.6) | 1.47 (1.16 to 1.95) | 1.00 (0.79 to 1.25) | 2.35 (2.04 to 2.96) |

A ratio below 1 occurred in none of the 40 (arm, run) pairs. These ratios are bad for the one network (it costs more). Both sides learned every task. The order control of K1 holds in direction
(teaching B4 first cost 1.31 times the easy-to-hard order by formula, medians; K1 said 1.42).
**rc07** gave the separate networks K1's own conditions (each a fixed size picked from 4 to 64 hidden neurons as the cheapest that learns every question, tuning cost not charged),
and **rc08** gave the one network the same (fixed size from 16 to 128). Ten new runs (13780 to 13789):

| Menu | Old weights step | Learning compute ratio by formula, one network / tuned separate | In seconds | Runs below 1 |
|---|---|---|---|---|
| four bracket tasks | 0.3 of the step | 14.9 (13.1 to 16.7) | 3.4 (2.0 to 5.0) | 0 of 10 |
| four bracket tasks | full step | 9.2 (7.3 to 12.0) | 2.2 (1.2 to 2.9) | 0 of 10 |
| 16-task ladder | 0.3 of the step | 46.7 (42.0 to 54.4) | 5.4 (4.7 to 6.8) | 0 of 10 |
| 16-task ladder | full step | 66.2 (59.5 to 77.7) | 6.5 (5.7 to 7.9) | 0 of 10 |

Tuned separate networks cost 167 to 212 million multiply-adds for the four bracket tasks and 175 to 218 for the ladder; the one network at a tuned size cost 1,350 to 2,100 and 11,800 to 14,500.

### 3.2 L4 (16-task ladder; rc02; ten runs, seeds 13700 to 13709)

L4 claimed: one network taught all 16 tasks costs about 0.85 times 16 tuned separate networks; a random order costs 2.24 times.

| Arm | Every task learned (of 10) | Learning compute ratio by formula | In seconds | Exposure ratio | Memory ratio |
|---|---|---|---|---|---|
| faithful (L4's design) | 10 | 22.8 (17.6 to 38.5) | 1.65 (1.39 to 2.07) | 1.27 (0.97 to 1.65) | 3.56 (3.30 to 5.06) |
| faithful, old weights at the full step | 10 | 61.0 (30.4 to 117.6) | 2.20 (1.65 to 3.64) | 2.02 (1.35 to 2.95) | 5.98 (4.67 to 8.92) |
| faithful, random order | 10 | 37.0 (20.5 to 58.9) | 2.16 (1.59 to 2.50) | 1.68 (1.22 to 2.29) | 5.45 (4.26 to 6.60) |
| full one program | 10 | 18.8 (15.2 to 30.6) | 2.62 (2.32 to 2.95) | 1.06 (0.84 to 1.24) | 6.00 (5.13 to 7.70) |

Against separate networks given every input (sep_all) the faithful arm is still 8.4 times by formula and 1.46 times in seconds. A random order cost 1.53 times the menu order by formula (L4: 2.24), so the order claim holds in direction only.

### 3.3 K3 (choosing the next task; rc03; ten runs, seeds 13700 to 13709)

K3 claimed: a learner that chooses its own next task beats a fixed order (30 of 30 runs), and most of the saving is skipping tasks already learned.
Here the chooser is the program's own (lowest quick-test loss), not K3's learning-progress rule.

| Order | Every task learned (of 10) | Learning compute by formula, million multiply-adds | Seconds | Tasks already right when their turn came | Times an old task was found wrong |
|---|---|---|---|---|---|
| chosen by the program | 10 | 7,420 (5,942 to 10,414) | 4.79 (4.06 to 5.59) | 0 | 180 (127 to 319) |
| menu order, easy to hard | 10 | 8,979 (7,597 to 11,585) | 4.28 (3.83 to 4.58) | 0 | 218 (160 to 286) |
| random order | 10 | 10,761 (8,041 to 21,325) | 5.11 (4.44 to 6.72) | 0 (0 to 1) | 364 (220 to 505) |
| hard to easy | 10 | 15,470 (12,769 to 24,936) | 6.54 (5.16 to 8.42) | 0 | 643 (528 to 871) |

By formula the chosen order costs 0.83 times the menu order (cheaper on 9 of 10 runs), 0.64 times random (9 of 10) and 0.48 times hard to easy (10 of 10). In measured seconds the chosen order costs 1.16 times the menu order (the quick tests cost real time that the formula counts as small) and 0.90 times random.

### 3.4 E1 (going back only to slipped tasks; rc04; 30 sequences of six three-input yes-or-no tasks, seeds 13710 to 13739)

E1 claimed: practising only slipped tasks learns as many tasks as practising every old task at every step, for about a fifth of the compute; never going back learns far fewer.

| Schedule | Share of the six tasks right at the end (mean) | Sequences with all six right (of 30) | Learning compute by formula, million multiply-adds (median) | Tasks given up (mean per sequence) |
|---|---|---|---|---|
| practise slipped tasks, look every third test | 0.850 | 11 | 230 | 0.80 |
| the same, look at every test | 0.844 | 11 | 212 | 0.80 |
| practise every learned task in every batch | 0.844 | 11 | 471 | 0.80 |
| never go back | 0.200 | 0 | 0.9 | 0 |

Slipped-only compute is 0.49 times practise-everything (ratio of medians; 0.53 as the median of the per-sequence ratios); on the 11 sequences where nothing was given up it is 0.68. E1 said 0.2. The number of tasks right was equal in 29 of 30 sequences. The share of 0.85 is below E1's 0.95: the tasks that ignore one input (same_ab, same_bc, same_ac) and the two bracketed logic tasks (and_then_or, or_then_and) were the ones given up (all 24 give-ups, in the slipped-only arm, were these five of the twelve tasks in the pool).

### 3.5 C2 (grow when stuck, then remove; rc05 and rc09; 20 runs, seeds 13740 to 13759)

C2 claimed: adding a neuron when learning stalls learns tasks plain training cannot, and removing idle neurons afterwards gave the smallest known network on 180 of 180 runs.
In this network the answer neurons read only the hidden neurons (no direct input-to-answer connection), so "and" and "or" need one hidden neuron and the exclusive-or-like tasks need two.

| Task | Smallest size any run reached | Grown network learned (of 20) | One fixed neuron learned | Fixed 2 / 3 / 4 neurons learned | Size before / after removal (median) | Ended at the smallest size after removal | Removal compute ÷ growth compute (median) |
|---|---|---|---|---|---|---|---|
| and, or, and_then_or | 1 | 20 each | 20 each | 20/20/20 | 1 / 1 | 20 of 20 | 0 |
| same | 2 | 20 | 0 | 1 / 13 / 16 | 3 / 3 | 9 of 20 | 7.0 |
| different | 2 | 20 | 0 | 1 / 13 / 16 | 3 / 3 | 9 of 20 | 7.0 |
| same_ab | 2 | 20 | 0 | 3 / 14 / 18 | 3 / 3 | 9 of 20 | 8.2 |
| parity3 | 2 | 20 | 0 | 2 / 15 / 17 | 3 / 3 | 5 of 20 | 10.7 |

Growth holds: the grown network learned every task on 20 of 20 runs; one fixed neuron learned none of the four it cannot do. Removal reaches the smallest size on 92 of 140 (task, run) pairs overall, but on the four tasks that need two neurons on only 32 of 80 (40 percent). rc09 allowed 1,000 retraining steps instead of C2's 300 after each deletion: the counts did not change (9, 9, 9, 5 of 20), and removal cost 23 to 36 times the growth compute. The budget is not the cause.

### 3.6 M2 (small grown networks, held-back questions; rc06; 20 runs, seeds 13760 to 13779)

M2 claimed: a network grown from one neuron with weight decay, stopped at the first size that fits, answers far more held-back questions than a 20-neuron network (sums 0.35 to 0.46 against 0.03 to 0.05; comparisons 0.90 to 0.94 against 0.75 to 0.79).
A third of each task's questions was held back, a different third each run. The numbers are shares of the held-back questions answered right (median of the runs that fitted every training question; all 20 of 20 fitted in every arm). Good is high.

| Network | add3 (a+b+c) | addsub (a+b-c) | n_compare (smaller, equal, bigger) | c_all_ops (calculator) |
|---|---|---|---|---|
| always giving the commonest answer | 0.14 | 0.12 | 0.38 | 0.19 |
| 20 hidden neurons, no weight decay | 0.21 | 0.21 | 0.81 | 0.12 |
| 20 hidden, decay 0.001 | 0.24 | 0.24 | 0.86 | 0.12 |
| grown from 1 neuron, no decay | 0.33 | 0.38 | 0.86 | 0.16 |
| grown, decay 0.001 | 0.43 | 0.43 | 0.90 | 0.19 |
| grown, decay 0.01 | 0.26 | 0.29 | 0.86 | 0.16 |
| a person's symmetry rule (the same sum in another order), `m2_baseline.py` | 0.90 | 0.52 | | |

The grown network ended with 5 to 8 hidden neurons on sums (M2: 2 to 3) and 2 on comparisons. The gain of the grown network with decay 0.001 over the 20-neuron network is 0.155 on sums (M2: about 0.3), 0.05 on comparisons, 0.07 on the calculator. The direction holds; the size is half or less of M2's, and the symmetry rule shows that the networks did not find the rule of addition (0.43 against 0.90 for add3).

### 3.7 The registered predictions and their computed verdicts

"Supported" means my prediction, written before the runs, came true. Each line gives the three or two tests of the prediction with the number found. All are in `experiments.jsonl`.

| Experiment | What I predicted before the runs | Verdict |
|---|---|---|
| rc01 K1 | in K1's design the learning compute ratio in seconds is above 1; every task learned on every run; teaching B4 first costs more than 1.2 times the easy-to-hard order | supported (1.40; 10 of 10 runs; 1.31 times, medians 3.32 and 2.53 billion multiply-adds) |
| rc02 L4 | in L4's design the ratio in seconds is above 1; at least 0.8 of runs learn everything; a random order costs more than 1.5 times the easy-to-hard order | supported (1.65; 10 of 10; 1.53 times, narrowly) |
| rc03 K3 | the program's chosen order costs less than the menu order and less than 0.8 times a random order; no task is already right at its turn | supported (0.83; 0.69; 0 tasks) |
| rc04 E1 | slipped-only practice leaves at least 0.93 times the share of tasks right that practise-everything does; compute below 0.6 times; never going back leaves below 0.7 times the share | supported (0.850 against 0.844; 0.49 times; 0.20 against 0.85) |
| rc05 C2 | growth: grown network learns the four hard tasks on at least 0.9 of runs and one fixed neuron on at most 0.2; removal ends at the smallest size on at least 0.9 of (task, run) pairs | **refuted** on the last part only (growth 1.0 and 0.0 supported; removal 0.66 over all seven tasks, 0.40 over the four that need two neurons) |
| rc06 M2 | the gain of the grown network (decay 0.001) over 20 neurons is below 0.10 on sums and below 0.05 on comparisons | **refuted** on the first part (0.155), supported on the second (0.048, a hair under the line) |
| rc07 | K1's design still costs more than separate networks of tuned fixed size, on both menus | supported (13.1 on brackets; 45.9 on the ladder) |
| rc08 | the same when the one network also has a tuned fixed size | supported (14.9; 46.7) |
| rc09 | with 1,000 retraining steps removal ends at the smallest size on more than 0.6 of pairs | **refuted** (0.40, the same as with 300 steps) |

Predictions that I wrote down as "the original does not hold" came out as expected for K1, L4, rc07, rc08, and the old finding was supported where I expected it (K3 direction, E1, C2 growth). I was wrong about the size of the M2 gain (I expected under 0.10, found 0.155) and about the cause of the removal shortfall in C2 (I expected the 300-step budget, found it is not).

## 4. Verdict for each of the six findings

| Finding | Verdict | Which part holds, which does not | Label for the part that does not hold |
|---|---|---|---|
| **K1** four bracket tasks on one network cost 0.71 to 0.85 times four separate networks | **Does not hold** | Learned every task and the order control hold. The compute ratio does not (1.3 to 1.5 in seconds, 6.7 to 8.2 by formula; below 1 on 0 of 40 pairs), nor does the memory ratio (1.6 to 2.1 against K1's 0.25), nor the tuned-both-sides check (rc08: 9 to 15 by formula, below 1 on 0 of 20) | **The agent made an assumption that does not hold, and more investigation is needed.** The assumption is the paper ledger: K1 charged the one network only for the task's own inputs and answer group (finding P4's audit). In the code the one network computes every hidden neuron on every input position. More investigation: whether a network that really reads only the inputs a task uses can realise the paper saving in seconds |
| **L4** 16-task ladder: about 0.85 times separate networks | **Does not hold** | Same as K1: 1.65 in seconds, 22.8 by formula, 0 of 10 runs below 1; tuned both sides (rc08) 47 to 66 by formula, 0 of 10 below 1. A bad order costing more holds in direction (random order 1.53 times the menu order, L4 said 2.24) | Same label as K1, same reason |
| **K3** choosing the next task beats a fixed order; saving mostly from skipping learned tasks | **Holds in part** | By formula the program's own chooser costs 0.83 times the menu order, 0.69 times random and 0.48 times hard to easy, and finds old tasks wrong less often (180 against 218). Does not hold: in measured seconds it costs 1.16 times the menu order; and no task was ever already right at its turn (0 of 160 task starts in the chosen arm; 2 in all 640 starts over the four arms), so skipping cannot be the source here | **The agent made an assumption that does not hold in this program, and more investigation is needed**: that tasks are already learned when their turn comes because other training taught them (my reading of K3, not checked against its code). Here each task opens or gets its own neurons, and it never was. Test the skipping claim in a program where every task shares every neuron |
| **E1** go back only to slipped tasks: same tasks learned for about a fifth of the compute | **Holds in part** | Learned as many tasks (0.850 against 0.844, equal in 29 of 30 sequences); never going back is far worse (0.20); compute 0.49 times by the ratio of medians, 0.53 by the median of per-sequence ratios (not 0.2). Only 0.85 of tasks were right at the end, not E1's 0.95: five of the twelve pool tasks were often given up | **The agent made an assumption that does not hold, and more investigation is needed**: a reason I did not check: a task that is given up runs to the 3,000-step limit in every arm and so dilutes the saving (the ratio is 0.68 on the 11 sequences with nothing given up, which is higher, so dilution is not the explanation). Why the five tasks are given up, and how E1 got a fifth, I did not find out |
| **C2** grow when stuck, then remove idle neurons: smallest network on 180 of 180 runs | **Holds in part** | Growth holds (20 of 20 against 0 of 20). Removal does not reach the smallest size: 40 percent on the tasks needing two neurons, unchanged with 1,000 retraining steps, and it costs 7 to 36 times the growth compute (C2 did not count it) | **The agent made an assumption that does not hold, and more investigation is needed**: C2's networks had direct input-to-answer connections (one neuron learned "same" on 6 of 10 runs); this network has none, and the smallest size differs. Removal of one neuron at a time from a three-neuron network stops at a local minimum, not at a budget limit (rc09) |
| **M2** small grown networks answer held-back questions | **Holds in part** | Direction holds on sums and comparisons (0.43 against 0.21 to 0.24; 0.90 against 0.81 to 0.86). Size does not: gain 0.155 on sums against about 0.3; the grown networks are 5 to 8 neurons, not 2 to 3; and a person's symmetry rule gets 0.90 on add3, so the network did not find addition's rule. The calculator: no gain beyond chance, as M2 said | **The agent made an assumption that does not hold, and more investigation is needed**: M2's tasks were sums of digits 0 to 7 with 100 questions; the bank's sums have digits 0 to 3 and 64 questions. I used different tasks, so the size gap may be the tasks and not the finding |

None of the six is a case of "the agent was wrong" in the owner's sense of a check showing the original number false under the original conditions: rc08 is the nearest, and it differs from K1 and L4 in the ledger (what is charged) and in the learner (Adam, 3,000-step limit), so I label K1 and L4 by the ledger assumption that the audit named.

## 5. The rule of no outside hands (section 0 of wiki/Formal definitions.md), the ten questions

Same program as finding Q3, so the answers are the same as the `oneprogram` handoff for the "full" arm; for the "faithful" arms and single-task runs:
1. Task named only by values on input neurons? **Yes** (word counts of the task's sentence; single-task runs have no instruction at all).
2. Answer neurons chosen by the network's own connections? **Yes** (all tasks on one shared set, largest output wins; the answer words are fixed from the menu before learning).
3. Every switched-off neuron switched off by a connection from another neuron? **Yes in "full"; not applicable in "faithful" and single-task arms** (nothing is switched off).
4. Every change while learning a written rule with its compute counted? **No, narrowly, as in Q3** (the QR arithmetic of SET is not charged in "full"). **The removal rule of rc05 and rc09 is a written rule and its compute is counted.** The tuning of rc07 and rc08 (trying sizes) is a person's search and is **not** charged on either side.
5. Every setting the same for all tasks and fixed before the run? **Yes**, except where an arm is itself a setting (decay 0, 0.001, 0.01, sizes in rc07 and rc08, fixed before the runs). The pilot seed 13790 was used only to time the code and to see that the faithful arms needed both settings of the old-weight step.
6. Does the learner decide for itself when a task is learned? **Yes** (its own test on every question).
7. Ordinary framework code, saved and loaded with standard tools? **Yes** (torch). I did not re-run the save and reload test; it is unchanged from Q3.
8. After loading, answers with only the question and instruction? **Not re-tested here.**
9. Every claimed saving shown in seconds? **Yes**, both formula and seconds are given everywhere.
10. Separate networks given the same rules, and is it said who picked their inputs and sizes? **Yes**: same learner; the inputs and answers were picked by a written rule that a person designed (sep) and the all-inputs version is given beside it (sep_all). In rc07 and rc08 the sizes were picked by trying, and the tuning cost is not charged to either side.

**Declared outside hands, and what would remove each:**
- The list of answer words and the word list of the instructions are fixed from the menu before learning (as in Q3). Removed when answer neurons are added by the network when a new answer appears.
- The order of tasks in the "menu order" arms is given by the menu. Removed by the program's own chooser ("chosen" arm, rc03).
- The random held-back split in rc06 is made by my code, as an evaluation only.
- The size search of rc07 and rc08 is a person's tuning. Removed by growth from small, which is what rc01 and rc02 do, at 2 times the cost for the separate networks.

## 6. The rule that tasks must be true

All tasks are bank tasks (`growing_networks/work/taskbank/bank.py`); each right answer is computed two independent ways and the bank's own check passes (`check_report.txt`). No made-up-answer control was used anywhere. The held-back questions in rc06 are true questions of the bank.

## 7. How sure I am

- **Sure:** K1 and L4 do not give a ratio below 1 in this program in any of the eight settings tried (20 of 20 runs per design, and 20 of 20 against tuned separate networks). C2's growth part. E1's equal learning and the damage of never going back.
- **Fairly sure:** the size of the compute ratios (they depend on the ledger, which charges the one network for all its input positions and for the instruction inputs; sep_all gives the one network a fairer comparison and the ratio stays above 1). Seconds are noisy (shared core).
- **Least sure:** the labels. For K3, E1, C2 and M2 the part that fails could be the rebuild's difference from the original and not the finding. The rebuild uses the one program's learner (Adam, step 0.05, growth by 2 neurons after a 20-step stall) and tasks from the bank, which are not always the original's tasks (M2 especially). I did not find out why five tasks of the E1 pool are given up in the shared network; that gap is the weakest point.
- **Not done:** the ladder with a network that reads only the inputs a task uses; E1 with the original task pool; M2 on digits 0 to 7; the reload test.

## 8. The command that would show me wrong

```
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/recheck
OMP_NUM_THREADS=1 taskset -c 9 ../../../.venv/bin/python rc.py k1 13790,13791,13792,13793,13794 $KIROCREW_SCRATCH/wrong_k1.json && ../../../.venv/bin/python - <<'E'
import json,os; r=json.load(open(os.environ["KIROCREW_SCRATCH"]+"/wrong_k1.json")); print([round(r[s]["arms"]["faithful_open"]["ledger_total"]/r[s]["sep"]["ledger_total"],2) for s in r])
E
rm -f $KIROCREW_SCRATCH/wrong_k1.json
```
It runs the K1 rebuild on five new random starts (about two minutes; it writes only to the scratch folder and removes its file). If the learning compute ratio by formula prints below 1 on most starts, my central verdict (K1 and L4 do not hold) is wrong. I expect values of 5 to 14.

## 9. Ideas for next rounds (also in the idea log)

1. Separate networks of tuned fixed size are 2 times cheaper than ones grown by the program's rule (rc07 against rc01: 13 against 6.7). Make growth cheaper (start larger, add more neurons per stall) and re-measure every older ratio.
2. The one network is charged for every input position and instruction input in every step. Let a neuron read only inputs with nonzero weight, then re-measure K1 and L4 in seconds.
3. Find out why same_ab, same_bc, same_ac, and_then_or and or_then_and are given up in the shared network of rc04.
4. Removal of idle neurons stops at 3 neurons for the exclusive-or-like tasks even with 1,000 retraining steps: try removing a neuron while training with weight decay on it, or growing with weight decay, and compare compute.
5. The grown networks of rc06 answered sums at 0.43 while a person's symmetry rule gets 0.90: test whether teaching a+b first (simple first) makes the symmetry appear in a+b+c, with held-back accuracy and an unrelated-task control.
6. The program's chooser is cheaper by formula and dearer in seconds: reduce the quick test's overhead and re-measure rc03.
