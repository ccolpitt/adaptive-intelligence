# 20261213 Handoff, round eleven: `selfpaced` (23:18 to about 00:30 UTC, logical core 0)

Nothing is running. Code, rows and logs (small json files, no weights) are in `growing_networks/work/selfpaced/`. Eight experiments are registered and reported (`sp001` to `sp008`), each with a verdict computed from a prediction written before the run. Notes are in `swarm/agents/selfpaced/notes.md`.

## The plain answer

**Yes. One learner that runs all of its own practice learns the task sets with less work than learners whose practice is laid out for it, and on the family where laid-out practice cost 57 times separate networks it costs 0.58 times.** Work means multiply-adds counted by the same ledger for every arm. On the 16-task ladder, on one shared network of 40 neurons, the self-paced learner used a median of 2.91 billion multiply-adds against 4.11 billion for the fixed easy-to-hard order with practice on every earlier task at every step (0.71 times) and 3.76 billion for the fixed order with practice only on tasks a test found wrong (0.77 times). It is not better than round six's chooser (2.71 billion; mine is 7 percent above in medians, 6 percent in paired medians, above on 8 of 10 starts). On the different-operations family it cost 0.76, 0.64 and 0.58 times the tuned separate networks at 4, 8 and 16 tasks (finding L6's laid-out practice: 57 at 16). The same network taught by laid-out practice cost 1.54 and 1.80 times the separate networks (`sp007`), so the saving comes from the rules, not only from the network design. A caution on size: the saving at 16 tasks needs the rule that adds neurons. With 32 neurons from the start the self-paced learner is level with separate networks (1.03).

## Words used

- **Work** (compute): multiply-adds. A training step on a task that is wrong costs 3 forward passes, a step on a task already right costs 1, a test costs 1 forward pass of the questions tested. Tests, growth and the final check are all charged. Two ledgers: the ladder's own (chooser's, no bias connections) and unrelated's connection count (biases and direct input links included).
- **Slip**: a test finds a task wrong that the learner believed right. **Open task**: a task not believed right and not given up.
- **Ratio**: my arm's work divided by the work of separate networks, one per task, on the same random start. Below 1 is good (cheaper than separate networks).
- **Learning compute ratio**: ratio of teaching work. **Answering compute ratio**: multiply-adds to answer one question to each task, shared over separate. **Memory ratio**: stored numbers, shared over separate.
- **fresh_w**: separate networks grown from small with a warm-up (finding N4's yardstick, growshared's code, read only).

## The learner: four rules plus one, exactly

The learner is handed a set of tasks (questions and answers) and a network that starts with H neurons in one shared layer, with a private answer group per task. Nothing else is given. It keeps, per task: believed-right (yes or no), the last 8 visit losses, the last loss; globally a step counter, a test timer, a window of recent choices, the sum of last losses of open tasks 30 steps ago, and per task the count of additions it was the focus of. About 20 numbers per task.

- **(a) Choose the next task.** Among open tasks, the one whose loss fell most (mean of the older 4 visit losses minus the newer 4); a task with fewer than 8 visits is tried first; with probability 0.1 a random open task; if no task has positive progress, a random open task. A task believed right is not trained. The visit loss is free (the training pass computes it).
- **(b) Decide when to test.** Every 25 steps, test every task believed right, in full. Variants tried in `sp002`: a quarter of the questions, adaptive period 5 to 50, only the 2 tasks with the most drift. The learner stops only when nothing is open and a full test of every task not given up finds all right.
- **(c) Practice only what slipped.** A task found wrong by a test becomes open again with its loss history cleared, so rule (a) trains it next. Nothing else is practised.
- **(d) Add neurons when stuck.** If the summed last loss of all open tasks has not fallen by 5 percent in 30 steps (and 30 steps have passed since the last addition), add 4 neurons to the shared layer with zero outgoing weights. Cap 160 neurons.
- **(e) Give up.** The task trained most in the window is that addition's focus. After 3 additions with the same focus and its loss not down by a fifth since the first, the task is given up. Needed because the stop rule would never fire on an unlearnable task.

## Table: learners against work and slips (`sp001`, ladder, 40 neurons, 10 starts not used for tuning, seeds 2000 to 2009; every run of every learner left all 16 tasks right)

| Learner | Work, billion multiply-adds, median (range) | Slips, median | Order tasks were learned |
|---|---|---|---|
| Fixed order, every earlier task trained at every step | 4.11 (3.34 to 6.04) | 344 | the hand order by construction |
| Fixed order, practice only on tasks a test found wrong (round seven's recipe) | 3.76 (3.06 to 5.21) | 193 | the hand order by construction |
| Round six's chooser (tests all 16 tasks every 25 steps) | 2.71 (2.28 to 4.22) | 70 | copy, not, and, or, expr3, same, different, add, B1, less, one_more, equal, calc, B2, B3, B4 |
| Self-paced learner | 2.91 (2.53 to 3.55) | 122 | not, copy, or, and, expr3, same, different, add, B1, less, one_more, calc, equal, B2, B4, B3 |

Rank agreement with the hand order (Kendall tau, 1 means identical): chooser 0.77, self-paced 0.72. As in round six, the order is set by how hard tasks are, not by the rule. B2, B3 and B4 take 98 percent of the work (B3 50, B4 37, B2 12). Why my learner has more slips than the chooser (122 against 70) I did not find out. Keeping the loss history after a slip lowered slips to 74 on tuning seeds but not work (`sp2.py`, exploratory).

## What each experiment found

| Id | Question | Result | Verdict |
|---|---|---|---|
| `sp001` | self-paced against laid-out practice, ladder | 0.71 and 0.77 of the two laid-out learners; 1.07 times the chooser in medians (the prediction allowed 1.05, so that part failed) | refuted (by my own 5 percent margin against the chooser) |
| `sp002` | cheaper ways to notice slips | tests are 1.0 percent of the work, so nothing can save much. Paired median against plain: quarter of questions 0.97, adaptive period 1.03, top 2 by drift 1.08, adaptive plus quarter 0.97. No task ended wrong in any run (the stop rule needs a full clean test). Supported by 0.4 percent on two parts: read as "no saving" | supported |
| `sp003` | a copy, a coin-flip task, a too-hard task | copy 0.3 percent of work. Coin-flip over 64 questions 0.4 percent, because the grown network memorises 64 coin flips in a few steps; this is not the unlearnable case. Starting at 8 neurons, 76 percent of additions had a bracket task (B1 to B4) as focus; all bracket tasks learned in 10 of 10. On 12 neurons that never grow, B2 to B4 stay unlearned in 10 of 10 | supported |
| `sp006` | a coin-flip task too big to memorise (B3's 486 questions) | With give-up: given up in 9 of 10 runs, 22 percent of work spent on it, ladder right in 10 of 10, 1.23 bn against 5.05 bn without give-up (which kept adding to 160 neurons) and 0.86 bn without the extra task. The learner pays 1.4 times for a task that teaches nothing, not nothing | supported |
| `sp004` | different-operations family, learning ratio | 0.76 (0.47 to 1.06), 0.64 (0.51 to 0.69), 0.58 (0.46 to 0.66) at 4, 8, 16 tasks; every task right in 10 of 10. Answering ratio 1.22 at 8 and 1.45 at 16; memory ratio 0.73 and 0.68 | supported |
| `sp007` | same network, laid-out practice | at 16 tasks, ratio to separate: fixed order every step 1.80, fixed order slipped only 1.54, self-paced on 32 neurons 1.03, self-paced from 8 neurons 0.58 | supported |
| `sp005` | three ratios on the ladder, 8 neurons start | learning 0.96 (0.89 to 1.13), answering 3.34, memory 2.11; ends at 68 neurons | supported |
| `sp008` | PyTorch port | median 0.82 bn, 1.03 times the numpy version | supported |

**Three ratios on the ladder** (self-paced learner grown from 8 neurons against `fresh_w`, 10 starts): learning compute 0.96 (about level; 1.00 in the connection-count ledger; good is below 1), answering compute 3.34 times (bad: every question runs all 68 shared neurons), memory 2.11 times (bad). For comparison round ten's one grown network with laid-out practice cost 3.30 times on the ladder. On the different-operations family at 16 tasks: learning 0.58, answering 1.45, memory 0.68. **Repaying dearer answering:** on the ladder, never (teaching is level and answering is dearer). On the family, the teaching saving is 5.4e7 multiply-adds against 4.5e3 extra per round of one question to each task, so about 12,000 rounds (190,000 questions) before the shared network's dearer answering eats the saving; at 8 tasks about 25,000 rounds.

## What was designed and what was found

Designed (mine): rules (a) to (e) and their settings, the three test variants, the extra tasks, the families' runs. Borrowed: the network and ledger (chooser's `ch_core.py`), the ladder tasks, unrelated's tasks and tuned separate networks, growshared's `fresh_w`. Found: the saving over laid-out practice is large and comes from rules plus growth, not network alone; tests are 1 percent of work; the learner is no better than round six's chooser; the give-up rule is needed (4 times cost without it).

## The rule of no outside hands

Met: every decision during learning (which task, when to test, what to practise, when to add neurons, when to give up, when to stop) is made by the five rules above, which run by themselves, and their compute is charged (tests, the drift calculation, growth, the final check). No outside program picks a stage, an order or a stopping time.

Not met, and it matters:
1. **Part 1 (answering).** Each task has its own answer group, and which group answers is chosen by the task's number, which is a lookup outside the network. The ladder, scaling and unrelated's networks work this way too. The task also tells the network which inputs are its own (a mask, used for its direct input links and for counting cost). Idea i310 logged.
2. **Part 3 (framework).** The main code is numpy. A PyTorch rewrite of the self-paced learner from the ladder (`sp_torch.py`, autograd and `torch.optim.Adam`) reproduced the cost (1.03 times), so the rules do not depend on numpy. Counted savings (skipped tasks, fewer tests) are shown as saved operations, not as measured time; I did not measure wall-clock savings.
3. Settings (window 30, 25-step test period, 4 neurons, step sizes, the three give-up numbers) were chosen by me on tuning seeds. The 30,000-step cap is an outside limit; no registered run reached it.

## How sure I am

- **High** that the self-paced learner costs well under both laid-out learners on the ladder at 40 neurons (below the slipped-only recipe on 9 of 10 starts and below every-step practice on 10 of 10 paired starts) and that tests are about 1 percent of its work.
- **Medium-high** that on the different-operations family it costs well under the separate networks at 16 tasks: 0.58 on starts 300 to 309, 0.61 on 3100 to 3104; 10 of 10 below 0.7. The separate networks use unrelated's cached sizes, tuned on 4 starts, and my learner got 10 settings of tuning on 4 starts; the shared learner has per-task answer groups with direct input links, which unrelated's shared network did not, and a larger step size (0.1). The ablation `sp007` shows laid-out practice on the same network does not get there, but I did not run a separate network with direct links.
- **Low** that progress-based choice beats the chooser or random choice among open tasks (round six already found that); here it is slightly worse.
- On the ladder the learner is level with separate networks in teaching and 3.3 times dearer in answering. I would not claim the owner's conviction (one network cheaper) from the ladder; on the different-operations family it holds for teaching, not for answering.
- The coin-flip result of `sp003` is not the unlearnable case; `sp006` is.

## The command that would show me wrong (49 seconds, other random starts, writes only `verify_<tag>.json` and `verify_<tag>_freshw.json`)

```
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/selfpaced && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 0 ../../../.venv/bin/python -W ignore verify.py 3200,3201,3202,3203,3204 mytag
```

It prints five claims, HELD or WRONG: self-paced under 0.9 times the slipped-only recipe on the ladder at 40 neurons; grown self-paced between 0.7 and 1.4 times `fresh_w`; self-paced under 1.0 times separate networks on 16 different operations; laid-out practice on the same network over 1.2 times; every task right. On starts 3100 to 3104 all five held (0.75, 1.17, 0.61, 1.60). Use a new tag each time.

## Files

`sp.py` (network, laid-out arms, self-paced learner; pinned by the registered records), `sp_run.py`, `sp_extras.py`, `sp_hard.py`, `sp_unrel.py`, `sp_ablate.py`, `sp_torch.py`, `fresh_w.py`, `register.py`, `collect.py`, `stats.py`, `verify.py`, `sp2.py` and `t2.py` (exploratory, not registered), rows `sp00*.json`, `unrel_*.json`, `abl_*.json`, `fresh_w_ladder.json`, tuning rows `tune*.json`, `unrel_tune_*.json`, `abl_tune_*.json`. Tuning seeds 1900 to 1909 and 100 to 103; registered runs 2000 to 2039 and 300 to 309.

## Next

1. Remove neurons after learning (idea i311) to cut the 3.3 times answering cost on the ladder.
2. Replace the task-number lookup with a gate driven by the question (i310).
3. Find why the self-paced learner slips more than the chooser.
