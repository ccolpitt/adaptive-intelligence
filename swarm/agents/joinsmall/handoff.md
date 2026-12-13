# 20261213 Handoff, round eleven: `joinsmall` (23:19 to about 23:45 UTC, 13 December 2026, logical core 4)

Nothing is running. Code, logs and result rows (small json files, no weights) are in `growing_networks/work/joinsmall/`. Five experiments are registered and reported (`js001` to `js005`, all verdicts "supported"; the predictions were written after tuning had shown the direction of the main effects, so the verdicts are weak evidence and the numbers matter more).

## The plain answer to the question in the box

**Almost, but not clearly.** On the four bracket tasks (small sums with brackets, each containing the one before), a learner that keeps tasks in groups of neurons and does not run the 10-step warm-up on a task that joins a group cost **0.85 times** the compute of separate networks given the same tricks (a ratio of two learning-compute totals; below 1 is good; this is the median over ten random starts not used for tuning, range 0.73 to 0.92, below 1 on 10 of 10 starts). The bar set in the brief was a median below 0.85 and below 1 on 8 of 10, so the first registered ten starts sit exactly on it (0.846), and ten further starts I ran afterwards gave 0.88 (range 0.67 to 0.99, below 1 on 10 of 10). On the 16-task ladder it cost 0.95 (range 0.76 to 1.05, below 1 on 8 of 10), which is not clearly cheaper. **Starting a joined task on only part of the group's neurons did not help; it made things dearer (1.01 to 1.29 times separate networks, against 0.85 for reading the whole group).** What did help was something not on the brief's list: dropping the warm-up for a task that joins a group.

## Words used below

- **Compute** is multiply-adds, counted as in round ten: a training step on q questions costs 3 times C times q, a test costs C times q, C being the connections one question uses. The new checks, warm-up, growth, practice and tests are all charged.
- **Learning compute ratio**, **answering compute ratio**, **memory ratio**: the learner's figure divided by the figure for separate networks (one network per task, same code and settings). Below 1 is good. Learning compute is the multiplications and additions spent in teaching; answering compute is the cost of answering one question after training, summed over the tasks; memory is the number of stored numbers.
- **Group**: a small network of tanh neurons (neurons with a smooth S-shaped activation function) that several tasks may share. **Join**: a new task is taught inside an existing group instead of in a network of its own. **Part**: the neurons of a group that a joined task reads.
- **Check** (the join test): before a task is taught, the learner measures how well each existing group already answers it, without changing the group. If the best loss (cross-entropy, 0.69 meaning "knows nothing") is below 0.2 times 0.69, the task joins. For a task with the same answer nodes as an earlier task the check copies that earlier task's answer weights (the "copy check", round ten's rule). For a task with no such earlier task (the 12 small ladder tasks and the operations) the learner trains a new set of answer weights for 5 steps on the group's frozen neuron outputs for 16 questions and measures the loss on 16 other questions (the "head-probe check").
- **Warm-up**: 10 training steps on only 32 of the task's questions before full training. **Practice**: training an old task of the same group, every 4th step, only for old tasks that a test (every 10 steps) found no longer fully right. **Step**: one pass over all of a task's questions.
- **`sepfinal`**: separate networks, one per task, with exactly this learner's code and settings (so it has every trick: growth from 16 neurons, warm-up, settings tuned per family). **`sep_g`**: round ten's separate networks. **`fresh_w`**: finding N4's separate networks. **`grp`**: round ten's groups. **`jfinal`**: this round's learner.
- Seeds (random starts): tuning 1000 to 1007; registered tests 1100 to 1109; extra check 1200 to 1209.

## What was designed and what was found

**Designed (mine):** `jg.py`, the learner (groups whose tasks each have their own answer nodes and a list of the neurons they read; Adam written by hand so that the step size can differ between old and new weights; the head-probe check; four rules for choosing a part; widening a part before adding neurons; head-only steps; locking); `jrun.py`, the runner; the settings per family (`FINAL` in `jrun.py`).

**Found (not designed):**
1. The warm-up damages a joined task. A joined task already answers 32 questions with loss 0.01 to 0.04 (finding O1). Ten steps on those 32 questions alone pull the copied answer weights away from that start. Skipping the warm-up only for joined tasks took the median from 0.97 to 0.85 times separate networks and B3 (the third bracket task) from 120 to 70 steps.
2. A part is slower than the whole. On B3, a head restricted to the best 24 of the group's 40 neurons has check loss 0.04 to 0.08 on 32 questions, yet the task then needs 175 to 275 steps instead of 70, and the lost steps cost more than the cheaper steps save.
3. Locking the shared neurons (the joining task gets only a few new ones) is 1.8 times dearer: the task needs about 290 steps.
4. Practice is not where the cost is: it is 4 percent of the joined learner's bill (tests 4 percent). 92 percent of the bill is training the new tasks themselves.

## The table of versions (bracket tasks, seeds 1100 to 1109; medians; ratio = compute divided by `sepfinal` compute for the same start)

| Version | Learning compute ratio against `sepfinal` (range) | Starts below 1 | B3 steps (median; `sepfinal` 180) | Tasks learned (starts with all four right) |
|---|---|---|---|---|
| `fresh_w` (N4's separate networks) | 1.60 (1.43 to 2.04) | 0 of 10 | 475 | 10 of 10 |
| `sep_g` (round ten's separate networks) | 1.00 | 0 of 10 | 180 | 10 of 10 |
| `grp` (round ten's groups, as reproduced) | 0.97 (0.85 to 1.17) | 6 of 10 | 115 | 10 of 10 |
| **`jfinal`: groups, no warm-up for a joined task** | **0.85 (0.73 to 0.92)** | **10 of 10** | **70** | 10 of 10 |
| join on a part by the smallest part keeping check loss under 0.1 (`jpart_fit`) | 1.01 (0.91 to 1.27) | 5 of 10 | 175 | 10 of 10 |
| join on the 24 neurons best correlated with the new answers (`jpart_corr`) | 1.29 (1.07 to 1.57) | 0 of 10 | 275 | 10 of 10 |
| join on the 24 neurons with the largest probe weights (`jpart_probe`) | 1.22 (1.06 to 1.57) | 0 of 10 | 220 | 10 of 10 |
| shared neurons at half the step size (`j_lr05`) | 0.89 (0.77 to 1.02) | 8 of 10 | 90 | 10 of 10 |
| shared neurons locked, 8 new neurons per stall (`j_lock`) | 1.81 (1.62 to 2.12) | 0 of 10 | 290 | 10 of 10 |
| practise an old task at every step (`j_les1`) | 0.83 (0.77 to 1.01) | 9 of 10 | 70 | 10 of 10 |
| 20 head-only steps first (`j_head20`) | 0.87 (0.76 to 0.90) | 10 of 10 | 70 | 10 of 10 |

Against the other yardsticks, `jfinal` costs 0.50 times `fresh_w` and 0.85 times `sep_g` on the bracket tasks. Practising at every step (0.83) came out a little better than the tuned every-fourth-step setting on these seeds; tuning had preferred every fourth, so the difference is inside the spread.

**The three ratios, `jfinal` against `sepfinal` (medians over 1100 to 1109):**

| Task set | Learning compute ratio | Answering compute ratio | Memory ratio |
|---|---|---|---|
| four bracket tasks | 0.85 (good) | 1.02 (level; slightly worse) | 0.83 (good) |
| 16-task ladder | 0.95 (slightly good) | 1.02 (range 1.02 to 1.11; level) | 0.87 (good) |
| operations, 4, 8, 16 tasks | 1.01, 1.03, 1.06 (slightly worse) | 1.00 | 1.00 |

Answering costs about the same because B3 still runs all 40 neurons of its group, as a separate B3 network has 40 neurons. Since answering is not cheaper, teaching being cheaper is never repaid by answering: there is no number of questions that makes the sum favour the groups beyond the teaching saving itself.

## The ladder and the small tasks (`js004`)

The head-probe check lets small tasks join. In every run: `not` joins `copy` (check loss 0.001), `different` joins `same` (0.02), and one more joined at the top, `B1` joining `calc` in 6 of 10 runs, and B3 joins B2 as before; three or four joins per run in all (3 in 5 runs, 4 in 5 runs). The ladder costs 0.95 times `sepfinal` (0.76 to 1.05). Round ten's groups cost 1.10 times `sep_g` on the ladder; `jfinal` is 1.01 times `sep_g` (round ten's separately tuned separate networks, 0.96 times `sepfinal`). The small tasks are about 1 percent of the ladder's bill, so letting them join changes the total little; B2, B3 and B4 are the bill, as in round ten.

## Unrelated tasks (`js005`)

On "different operations on the same two numbers", the check sent every task to a network of its own in every run at 4, 8 and 16 tasks (zero joins on 30 of 30 runs). The cost is the cost of the checks, which grows with the number of groups: 1.01, 1.03 and 1.06 times `sepfinal`. So the ratio stays near 1 against separate networks with the same code. **Caution:** my separate networks on this family are dearer than finding N4's separate networks (`fresh_w` is 0.76, 0.80 and 0.85 times `sepfinal`), because I tuned the operations family only briefly (starting neurons 8, growth step 8, no warm-up). Against `fresh_w` the learner costs 1.33, 1.29 and 1.25 times. The honest statement is: the check does what it should (nothing is wrongly shared), and the part of the cost above 1 that is due to sharing is small (1 to 6 percent); the gap to `fresh_w` is a weaker separate learner on this family, which I did not fix.

## Where the remaining cost is

On the bracket tasks, `jfinal`'s bill is B1 0.3 percent, B2 20 percent, B3 38 percent, B4 41 percent (medians). Sharing helps only B3 (70 steps against 180). B2 and B4 do not pass the check (B2's loss inside B1's group is 0.27 to 0.37, B4's in any group 0.9; the threshold is 0.14) and cost what separate networks cost. Even if B3 cost nothing the ratio would be about 0.53 (B3 is 38 percent of 0.85), so the saving left in B3 is bounded; B2 and B4 are 61 percent of the bill and sharing does not touch them. To pass 0.85 clearly, B2 and B4 need to be cheaper, by something other than sharing (idea logged).

## The rule of no outside hands

- **When the network answers.** Each task has its own answer nodes. In `jg.py`, a question is answered by computing the group's neurons and then that task's answer nodes. Which group and which answer nodes are used is looked up by the task's name in Python (a dictionary held by the program, not by a neuron). So the routing of a question to its group **does not meet part 1 of the rule**: it is a table held outside the network, as in round ten's groups. It could be met by running every group on every question and letting each task's answer nodes read only their own group's neurons, or by an instruction input that gates; I did not build either. The cost figures "answering compute" assume only the task's own group runs (the "whole group" column). Nothing at all changed when parts were used, because the parts did not help and are not in `jfinal`.
- **When it learns.** Every decision is a written rule that runs by itself and is charged: the check, the join threshold, the head-probe, the size of the part, widening it, adding neurons on a stall (loss fell by less than 10 percent in 20 steps and the task is not yet right), the test of old tasks every 10 steps, practice on slipped old tasks. No person chose anything case by case at run time. The settings were chosen by me on tuning seeds before the registered runs; that is design, not an intervention while learning.
- **Ordinary framework.** The code is PyTorch. The learning-rate difference between old and new weights uses a hand-written Adam (the same update as `torch.optim.Adam`) because the library optimiser cannot give different rows different step sizes. The "part" savings were real in code: the task's neuron list is applied by indexing the weight matrix, so the multiplications are really skipped; but see the first bullet about who holds the list.

## How sure I am

- **High** that reading only part of a group is dearer than reading the whole group on these tasks: three different ways of choosing the part were above 1.0 on 10 of 10 starts in each case, and in tuning on eight other starts too.
- **High** that dropping the warm-up for joined tasks saves steps (B3 70 against 115 to 180 on 10 of 10 starts) and **medium** on its size: 0.85 on the registered ten starts and 0.88 on the extra ten. Pooled over 20 starts the median is about 0.86. So "below 0.85" is about at the edge and may be missed on other starts.
- **Medium** on the ladder (0.95, below 1 on 8 of 10).
- **Low-to-medium** that there is no better rule for B2 and B4; I did not try ways to make a task that does not join cheaper.
- **Caveats.** The settings and the two main choices (no warm-up for a joined task, no part) were found by tuning on seeds 1000 to 1007 before the registered runs; the predictions were written after tuning, so the "supported" verdicts do not separate prediction from tuning. `sepfinal` has grown-from-small, warm-up and tuned settings but I did not tune its growth step as hard as I tuned the joined side's lesson and join settings, so the joined side might be favoured by a few percent; on the ladder, round ten's separately tuned `sep_g` is 4 percent cheaper than `sepfinal` (0.96), so the ladder gain against `sep_g` is 1.01. Operations were tuned lightly. Tasks are tiny, one hidden layer.

## The command that would most quickly show me wrong (about 1 minute, other random starts, writes only `rows_verify_<tag>.json`)

```
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/joinsmall && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 4 ../../../.venv/bin/python -W ignore jrun.py nested 4 1300,1301,1302,1303,1304,1305,1306,1307,1308,1309 rows_verify_mytag.json 'sepfinal;jfinal;jpart_fit' && ../../../.venv/bin/python tab.py rows_verify_mytag.json 'jfinal;jpart_fit' sepfinal
```

I am shown wrong if `jfinal` is not below 1 on at least 8 of 10 starts, or if `jpart_fit` (reading only part of the group) comes out below `jfinal`. On starts 1200 to 1209 it printed 0.88 for `jfinal`, below 1 on 10 of 10. Use a new tag each time (the same tag resumes). Replace `nested 4` by `ladder 16` for the ladder (about 3 minutes).

## What I would do next

1. Make B2 and B4 cheaper by something other than sharing (they are 61 percent of the bill and cost the same as separate networks). For example, a larger growth step applied from the second stall, or starting at 32 neurons.
2. Replace the lookup by task name with answer nodes that read their own group only, so that part 1 of the rule of no outside hands is met and the answering cost is real.
3. Re-tune `sepfinal` as hard as `jfinal` (growth step per task, warm-up length) before quoting 0.85 as final.
4. Operations: tune the separate learner on this family until it matches `fresh_w`, then re-measure the 1.25 to 1.33.

## Files

`growing_networks/work/joinsmall/`: `jg.py` (the learner), `jrun.py` (runner; settings `FINAL`, variants `ALIAS`), `register.py` (the five registrations), `reports.py` (tables and registered results; `python reports.py table` prints everything), `tab.py`, `show.py`, `diag1.py` (the check on how many neurons B3 needs), `runall.sh` (the registered batch), `log_*.txt`, `rows_final_{nested,ladder,ops4,ops8,ops16}.json` (registered rows), `rows_t*.json`, `rows_l1.json`, `rows_o*.json` (tuning rows, seeds 1000 to 1007), `rows_verify_a.json` (seeds 1200 to 1209). Notes in `swarm/agents/joinsmall/notes.md`. Nothing outside these folders was written; `growshared/` and `copyadapt/` were only read.
