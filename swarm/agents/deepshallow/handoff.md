# 20261216 Handoff: `deepshallow`, round thirteen

Written about 03:50 UTC on 16 December 2026. Agent `deepshallow`, logical core 1 only, random starts (seeds) 13100 to 13109 (experiment ds01), 13110 to 13119 (ds03) and 13150 to 13159 (ds04); 13190 to 13192 for the final check command. Nothing of mine is running. Code, raw results and tables: `growing_networks/work/deepshallow/` (no weight files; networks lived in memory). Registered and reported: `ds01`, `ds03`, `ds04` (the number `ds02` was not used).

## 1. The plain answer

**Learning that both learns the rule and lasts, with no practice of the task, appeared only when two outside hands were added to growing from one neuron with weight decay; no rule that the network follows alone gave it.** Of 27 rules of teaching (1,620 runs, 10 random starts on each of 6 tasks), none gave the "deep" kind (held-back accuracy at least 0.25 above the commonest answer and durability at least 0.25 above the commonest answer) in more than 7% of runs without practice; growing with weight decay alone learned the rule in 82% of runs and kept none of it after two later tasks (durability 0.14 below the commonest-answer share). Adding (a) a loss for each later task counted only over the answer values that task uses and (b) locking the old neurons while later tasks are taught raised the deep share from 0.00 to 0.60 (confirmed on new random starts: 0.60), at the same held-back accuracy, at about 2.5 times the exposures for the later tasks. An early sign read at first learning separates rules of teaching (small first-layer weights, rank correlation 0.51 with held-back accuracy on new starts) but not runs of one rule (median absolute correlation 0.16 to 0.35).

### Words used here

- **Question, task, exposure, exposures to learn**: as in `wiki/Formal definitions.md` sections 2 and 2a. One training step shows every training question once, so exposures to learn = steps until every training question is right. A third of each task's questions is held back from training (each target has at least 21 held-back questions).
- **Held-back accuracy G**: share of held-back questions answered right. **Commonest-answer share c**: the share one gets by always giving the commonest answer of the held-back questions; **d**: the same for the training answers. Both are the floors: 0.10 to 0.65 depending on the task.
- **Durability D**: share of the target's training questions still right after two later true tasks of another skill were taught, one after the other, with no practice of the target. Reported as D minus d ("durability above commonest"). Below 0 means the answers were forgotten more than a guess would be.
- **Kinds** (thresholds written at the top of `dp.py` before any registered run): *memorised* (G - c at most 0.10, D - d below 0.25); *lasting but memorised* (G - c at most 0.10, D - d at least 0.25); *rule learned, fragile* (G - c at least 0.25, D - d below 0.25); *deep* (G - c at least 0.25, D - d at least 0.25); *partial* (G - c between 0.10 and 0.25, reported apart); *not learned* (a training question still wrong at the step cap).
- **Rule of teaching**: one fixed way of teaching the target (network size, weight decay, growth, noise, order of tasks, and so on). **Grown from one neuron**: a neuron is added when the training loss has not fallen by 1% in 60 steps. **Weight decay**: a small pull of every first-layer weight toward zero at each step. **Lock**: while a later task is taught, the gradients of the old neurons' weights and of the output bias are set to zero, so only neurons added during that later task learn. **Answer range** (loss counted over only the answer values the later task uses): the softmax of a later task is taken over the answer neurons whose value occurs among that task's answers.
- **Tasks** (from the task bank, all true): add3, add4, sub3 (sums and differences of digits 0 to 3), count6 (number of switches on among six), lit_less (does the left strip of three lit cells light fewer than the right strip), B2 ((a op b) op c). Later tasks: max3 and equal3 for the sums, parity4 and parity6 for count6, two parity tasks on strips for lit_less, c_all_ops and n_mul for B2.

## 2. What was designed and what was found

**Designed.** `dp.py` (one run = one rule, one target, one start: teach, classify, teach two later tasks, measure), `exp.py` (driver), `analyse.py` (tables), `earlysign.py` and `deepsign.py` (early signals), `register.py`, `register2.py`, `report.py`. The measuring kit is `growing_networks/work/qualities/ql.py` (imported, not changed). 27 rules in ds01: weight decay 0.003 and 0.01; grown with weight decay 0.003 and 0.01; removing neurons after learning (fixed and grown); noise on inputs; noise on first-layer weights; dropout; half the training questions; related tasks together; related tasks first; overlearning (continue until training loss at most 0.02 or 0.05); Levenberg-Marquardt (curvature method of finding Q5); spaced showings of the target again at steps 10, 20, 40... (**this is practice**, tagged PRACTICE in the tables); growing then switching on 16 spare neurons (my own); noise on inputs while growing (own); a low learning rate for later tasks (own); lock old neurons (own); and combinations. Three further rules that pull the weights back toward their old values during later tasks (anchor 1 and 10) were tried in a smoke test (seeds 1 to 5) and dropped: they kept at most 0.09 of the target and took 10 to 18 seconds a run.
**Found.** In order, ds01, ds03, ds04.

### ds01: 27 rules, 6 tasks, 10 starts (1,620 runs), 20261216

Shares of runs by kind (each row is 60 runs; the rules listed are those that matter; the full table is `tables_ds01.md`). "Above commonest" means above the commonest-answer share (floor); higher is better for both.

| Rule of teaching | not learned | memorised | lasting but memorised | partial | rule learned, fragile | deep | held-back accuracy above commonest (mean) | durability above commonest (mean) | exposures to learn (mean) | live neurons |
|---|---|---|---|---|---|---|---|---|---|---|
| r01 32 fixed neurons (plain control) | 0.00 | 0.40 | 0.05 | 0.25 | 0.30 | 0.00 | 0.19 | -0.05 | 287 | 32 |
| r03 fixed, weight decay 0.01 | 0.00 | 0.37 | 0.00 | 0.27 | 0.37 | 0.00 | 0.24 | -0.11 | 433 | 32 |
| r04 grown, weight decay 0.003 | 0.00 | 0.00 | 0.00 | 0.18 | 0.82 | 0.00 | 0.50 | -0.14 | 1,621 | 3.4 |
| r05 grown, weight decay 0.01 | 0.00 | 0.02 | 0.00 | 0.10 | 0.88 | 0.00 | 0.52 | -0.14 | 1,601 | 3.2 |
| r10 fixed, dropout 0.3 | 0.00 | 0.35 | 0.02 | 0.20 | 0.37 | 0.07 | 0.28 | -0.05 | 620 | 32 |
| r12 fixed, related tasks together | 0.00 | 0.35 | 0.03 | 0.22 | 0.38 | 0.02 | 0.22 | -0.01 | 319 | 32 |
| r15 fixed, overlearning | 0.00 | 0.30 | 0.05 | 0.18 | 0.43 | 0.03 | 0.27 | 0.01 | 715 | 32 |
| r20 fixed, Levenberg-Marquardt | 0.00 | 0.68 | 0.03 | 0.23 | 0.05 | 0.00 | 0.03 | -0.06 | 17 | 32 |
| r21 fixed, spaced showings (PRACTICE) | 0.00 | 0.37 | 0.08 | 0.25 | 0.27 | 0.03 | 0.19 | 0.08 | 287 | 32 |
| r22 grown, spaced showings (PRACTICE) | 0.00 | 0.00 | 0.00 | 0.18 | 0.80 | 0.02 | 0.50 | -0.03 | 1,621 | 3.4 |
| r27 grown, lock old neurons only | 0.00 | 0.00 | 0.00 | 0.18 | 0.82 | 0.00 | 0.50 | -0.11 | 1,621 | 3.4 |
| r11 fixed, half the questions shown | 0.92 | 0.00 | 0.00 | 0.05 | 0.03 | 0.00 | 0.11 | -0.02 | 3,719 | 32 |

What this shows. (1) Held-back accuracy and durability separate: the grown rules have the highest held-back accuracy (0.50 to 0.52 above commonest, against 0.19 for the plain fixed network) and the lowest durability (0.14 below commonest). (2) Of the rules without practice, the best deep share is 0.07 (dropout) and the next 0.03 (overlearning), which is below what 60 runs can tell from zero. (3) The curvature method learns in 17 exposures (against 287) and memorises in 68% of runs: few exposures is not deep learning (as in finding Q5). (4) Spaced showings raise durability by only 0.08 to 0.13 here, in the short run tested. (5) Locking old neurons alone, with no change to the loss, left durability at -0.11 (-0.14 without lock): not enough alone. (6) Removing neurons after learning, related tasks together or first, noise on inputs or weights, a low learning rate for later tasks and widening after growth changed neither held-back accuracy by more than 0.1 nor durability by more than 0.1.
Registered verdict: **refuted** (parts: grown mostly fragile supported; plain fixed memorised share at least 0.4 refuted: share was 0.45 but the judge compares medians of 0/1 lists, so it reads 0; lock better than plain growth refuted by 0.003 in the median; practice better than lock supported; overlearning lowers held-back accuracy supported). Deep share of r04 at most 0.10: supported (0.00).

### ds03: answer range and lock (420 runs, new starts 13110 to 13119), 20261216

Tested because ds01 and a smoke test (seeds 1 to 5) pointed to the later tasks' training pushing the target's answer neurons down and rewriting the shared neurons. The two changes were registered before the runs (the record's note says 02:40; it was 02:34).

| Rule | rule learned, fragile | deep | lasting but memorised | held-back accuracy above commonest | durability above commonest | exposures for the target | exposures for the two later tasks | neurons added for later tasks |
|---|---|---|---|---|---|---|---|---|
| r04 grown, weight decay 0.003 (reference) | 0.85 | 0.00 | 0.00 | 0.49 | -0.14 | 1,633 | 331 and 389 | 0.8 |
| r31 as r04, answer range for later tasks | 0.85 | 0.00 | 0.00 | 0.49 | -0.09 | 1,633 | 207 and 328 | 0.7 |
| r32 as r31, and old neurons locked (**range + lock**) | 0.25 | **0.60** | 0.00 | 0.49 | **0.32** | 1,633 | 1,011 and 802 | 4.7 |
| r34 r32 with weight decay 0.01 | 0.27 | 0.65 | 0.00 | 0.50 | 0.33 | 1,611 | 921 and 791 | 4.7 |
| r35 r32 with related simpler tasks taught together with the target | 0.18 | **0.70** | 0.02 | 0.50 | 0.40 | 2,062 | 775 and 810 | 4.3 |
| r36 r32 with neurons removed after the target is learned | 0.27 | 0.60 | 0.00 | 0.49 | 0.33 | 1,633 | 1,230 and 1,037 | 4.5 |
| r33 32 fixed neurons, answer range only | 0.10 | 0.17 | 0.32 | 0.17 | 0.30 | 264 | 90 and 107 | 0.0 |

Neither change alone works (r31, ds01 r27); both together do (interaction). Held-back accuracy is unchanged because the target is taught exactly as in r04. **By task** (share of runs that were deep for r32, 20 runs each over ds03 and ds04): add3 17, add4 18, sub3 15, count6 20, lit_less **0**, B2 **2**. It fails on lit_less because both later tasks give yes or no, the same two answer values as the target: the range does not separate them and the new neurons write over the target's answer on those same two neurons (durability -0.18). That is a real output-channel clash, not a bug; channels that mean different things need different answer neurons (section 2b). It was weak on B2 (durability 0.20 above commonest, and held-back accuracy only 0.29 above). Counting deep runs per 1,000 exposures spent on the target, the best is r33 (fixed, answer range only; 0.63 to 0.84 per 1,000) because it is cheap (264 exposures), but its deep runs are 17 to 22% and almost all on add4; r32, r34, r35 give 0.34 to 0.40 per 1,000 with deep in 60 to 70% of runs.
**Costs.** Locking made the later tasks cost about 2.5 times as many exposures as when they share neurons (1,011 and 802 against 331 and 389) and added 4 to 5 neurons: 3.3 for the target plus 4.6 for the later tasks is 8 live neurons against 32 for the fixed network (memory ratio about 0.25 by neuron count). Learning compute (counted: 3 x questions x live connections per step, target plus two later tasks): 4.0e7 against 1.19e8 for the plain fixed network, a learning compute ratio of 0.34 (below 1 is good); by the clock, 2.1 seconds a run against 0.2 seconds (the grown network took more steps, each step cheaper, but more steps cost time in this code; so the saving is in counted multiplications, not in seconds, and the rule of no outside hands asks for seconds: see section 4, question 9). The exposures to learn the target are 5.7 times those of the plain fixed network (1,633 against 287), which is the cost of the rule learning.
Registered verdict: **refuted** on one part only. Share of deep runs of r32 at least 0.5 (supported), of r31 at most 0.2 (supported), of r04 at most 0.1 (supported), held-back accuracy of r32 not lower than r04's (supported), later tasks learned in 90% of runs (supported: 100%), lasting-but-memorised share of r33 at least 0.2 (judge read the median of a 0/1 list: 0; the share was 0.32, so by shares it holds).

### ds04: confirmation and early sign on new starts 13150 to 13159 (300 runs), 20261216

Confirmation: deep share 0.60 for r32 (ds03: 0.60), 0.70 for r35 (0.70), 0.00 for r04 (0.00), 0.03 for r01 (0.00), 0.22 for r33 (0.17). The results held on seeds not used for choosing anything.

Early sign (signals read when the target is first learned, before any later task). Rank correlation (0 means no link; 1 means they always rise together) with held-back accuracy above commonest:

| Signal (sign chosen so that higher should mean a better run) | all runs pooled, discovery runs (ds01, ds03; 1,980) | all runs pooled, new starts (ds04; 300) | inside one rule and one task, median absolute value, new starts |
|---|---|---|---|
| small first-layer weights (minus the size of the weights) | 0.48 | 0.51 | 0.34 |
| few live neurons | 0.44 | 0.47 | 0.31 |
| low participation ratio (few directions used by the hidden activity) | 0.48 | 0.51 | 0.25 |
| large margin of the right answer over the runner-up | 0.31 | 0.37 | 0.35 |
| low training loss at first learning | 0.40 | 0.47 | 0.32 |
| many exposures to learn (minus the log of exposures) | -0.56 | -0.68 | 0.34 |

A cut on one signal, fit on ds01 and ds03 and scored on ds04, tells "rule learned" from "not" with accuracy 0.72 to 0.81 against 0.65 for always guessing the commonest kind (best: weight size per live neuron 0.81, number of live neurons 0.78, exposures 0.79). Inside one rule and one task the signals carry little (median absolute correlation 0.16 to 0.35). This is the same pattern as finding Q7: the sign separates rules of teaching, mostly because the grown networks are small, and does not pick a good run of one rule. Among the runs of the four range-plus-lock rules, held-back accuracy and exposures separate deep from fragile (area under the curve 0.86 and 0.84 on ds04; 0.5 means no information), but that is the task confound (add and count tasks are deep, B2 and lit_less are not); the early signals read from the network (weight size, margin, participation ratio) are at 0.34 to 0.59, little better than chance (`tables_deepsign.md`).
Registered verdict: **inconclusive** by the judge (the two early-sign parts had one value each; it needs three). By my reading: best-signal pooled correlation at least 0.5 holds (0.51, barely); inside-one-rule below 0.3 fails (median of the seven medians is 0.32); deep share of r32 at least 0.5 supported; r01 at most 0.05 supported.

## 3. Short answers to the five items of the brief

1. **Classified** every run into the four kinds, thresholds written first, only tasks with at least 21 held-back questions (add3, add4, sub3, count6, lit_less, B2).
2. **Experiments**: 27 rules on 6 tasks and 10 random starts (ds01), 7 further rules (ds03, 420 runs), and a confirmation (ds04, 300 runs): 2,340 runs.
3. **Which rules give the deep kind most often per exposure**: only range-plus-lock rules do (60 to 70% of runs), at 1,633 to 2,062 exposures for the target (and 1,500 to 2,000 more for the later tasks). **Rules that keep the held-back accuracy of growing with weight decay while fixing its durability: yes, r32, r34, r35, r36** (held-back accuracy unchanged at 0.49 to 0.50 above commonest; durability from -0.14 to +0.32 to +0.40), with two outside hands (section 4) and not on lit_less.
4. **Durability with no practice**: what raised it was giving each later task its own answer range together with locking old neurons. What did not: weight decay, pruning, noise, dropout, related tasks, a lower learning rate for later tasks, widening after growth, locking alone, answer range alone (+0.05 only).
5. **Early sign**: small first-layer weights, few live neurons, low participation ratio; they separate rules, not runs of one rule.

## 4. The rule of no outside hands

Ten questions of section 0, answered for r32 to r36 (the other rules differ only where said):

1. Task named only by values on the input? **Yes**: the input holds the question and an instruction that describes the task (slots read, operations); no bare task number; the descriptions are mine.
2. Answer neurons chosen by the network's own connections? **No for r31 to r36**: the later task's loss is counted over the answer values the teacher says it uses (**declared outside hand 1**). What would remove it: the network picks its own output channel (finding Q4 and the `channels` agent), so a later task writes on its own channel. **Yes for the other rules.**
3. Neurons switched off by a connection from another neuron? **Not applicable**: nothing is switched off when answering.
4. Every change while learning a written rule with compute counted? **Mostly**: growth, pruning and lock are written rules and their compute is counted. **The lock is started by the teacher** saying that a later task begins and which neurons are old (**declared outside hand 2**). What would remove it: a growth rule keyed to the instruction input, so that neurons learned under one instruction are not changed by gradients of a different instruction. Spaced showings (rules r21, r22) have the teacher choose what to practise (practice, and labelled so).
5. Every setting the same for all tasks and fixed before the run? **Yes**, per rule; chosen by me on a smoke test (seeds 1 to 5, disclosed).
6. Does the learner decide when a task is learned? **No**: the program checks that every training question is right (allowed for now by the ruling of 15 December).
7. Ordinary framework code, saved and loaded with standard tools? **Framework: yes (PyTorch). Saved and loaded: no.**
8. After loading, answers with only the question and the instruction? **Not tested.**
9. Every claimed saving shown in seconds? **No.** The learning compute ratio is by formula (0.34); by the clock the grown rules took 2.1 seconds a run against 0.2 for the fixed network.
10. Separate networks as comparison given the same rules? **Yes**: the plain fixed network (r01) and the same with each add-on; the sizes (32, grown to 24) were my choice.

## 5. The rule that tasks must be true

Every answer taught is true: the answers come from the task bank's rules (sums, counts, brackets, comparisons, parity). **No shuffled answers and no controls with made-up answers were used anywhere.**

## 6. How sure I am

- **Solid:** no no-practice rule without the two outside hands gives more than 7% deep runs (1,620 runs; 60 per rule); grown with weight decay learns the rule and keeps none of it (ds01, ds03, ds04, 180 runs, durability 0.13 to 0.14 below commonest each time); range plus lock raises the deep share to 0.60 to 0.70 on two separate sets of 10 starts (seeds 13110 to 13119 and 13150 to 13159).
- **Fair:** neither change alone works (ds01 r27 and ds03 r31, 60 runs each; the combination is the finding). The by-task result: deep on add3, add4, sub3, count6 (75 to 100%), not on lit_less (0 of 20) or B2 (2 of 20).
- **Weak / not measured:** (a) Durability here is the target's accuracy after two later tasks in one order (the later tasks differ by set); longer or different later sequences were not tried. (b) The lock keeps the old neurons exactly, so it protects durability by not changing anything; it prevents the kind of transfer where later tasks change what the earlier ones use. Forward help (finding Q7's control) was not measured; I did not test whether later tasks are helped by the target, only that they are learned (100% of runs). (c) Cost of later tasks went up 2.5 times. (d) Early signals: the predicted bound for within-rule signals (below 0.3) missed (0.32). (e) The held-back accuracy of B2 and lit_less (0.29 and 0.25 above commonest) is partial in many runs, so "deep" is rarer there for that reason too. (f) The rule of seconds (question 9) is not met. (g) The judge compares medians of 0/1 lists for share parts, so two registered verdicts read worse than the shares themselves; the verdicts are left as the judge computed them.
- **Tuning disclosed:** a smoke test on seeds 1 to 5 fixed the code and let me drop three rules and add the answer-range and lock rules (the idea came from reading ds01's first 400 runs, seeds 13100 to 13102, before registering ds03; ds03 and ds04 used other seeds).
- **Against the owner's convictions:** conviction 4 (deep over memorisation) is helped by this result, not refuted: a deep kind exists under two declared outside hands. Conviction 1 and 2 are not tested here.

## 7. The command that would show me wrong

Under a minute (36 seconds measured), other random starts, writes only `results/check1.jsonl` (new name, no registered file touched), and cleans up in the second line:

```
cd /local/home/cmcol/projects/adaptive-intelligence && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 1 .venv/bin/python -W ignore growing_networks/work/deepshallow/exp.py --out check1 --seeds 13190 13191 13192 --targets add4 count6 --rules r01_fixed r04_grown_wd003 r31_grown_wd003_range r32_grown_wd003_range_lock > /dev/null && .venv/bin/python -W ignore growing_networks/work/deepshallow/analyse.py check1 | head -7
rm growing_networks/work/deepshallow/results/check1.jsonl growing_networks/work/deepshallow/results/check1_summary.json growing_networks/work/deepshallow/tables_check1.md
```

It would show me wrong if r32 did not have a deep share clearly above r31 and r04 (it had 6 of 6 against 0 of 6 and 0 of 6 when I ran it) or if r04's durability above commonest were above 0.

## 8. What I would do next

1. Remove outside hand 1: let the network choose its answer channel for each later task (the channels agent's scheme) and check that the answer-range effect remains. Test lit_less with a channel for yes or no for each task.
2. Remove outside hand 2: a lock keyed to the instruction input. Measure forward help with the shuffled-answer-free control (an unrelated true task) and the exposures of later tasks against learning from nothing.
3. Fix B2 (weak held-back accuracy) and the 2.5 times cost of later tasks (let later neurons start from old ones copied, then locked).
4. Longer sequences of later tasks (five instead of two); count how durability falls with the number of later tasks.
5. Ideas i384 to i387 are in the idea log.
