# 20261216 Handoff, round thirteen: `channels` (the fewest output channels, and a formal rule for which one is in use)

Written 2026-12-16. All numbers below were obtained on 2026-12-16 between about 02:20 and 03:30 UTC, on logical core 4, in PyTorch, with the seeds named in each table (13400 to 13463; pilot seed 13490 was run once and never reported). Code: `growing_networks/work/channels/` (`ch.py` network, channels, evaluator and training schemes; `run_c.py` runner; `analyze_c.py` tables; `register.py`; raw results `results/*.jsonl`; tables `c1_tables.md` to `c8_tables.md`). Reading: `swarm/agents/channels/reading.md`. Proposed replacement text for section 2b: `swarm/agents/channels/proposed_2b.md`. Experiments registered before they ran: ch001 to ch007, with verdicts in `growing_networks/records/experiments.jsonl`. Nothing is running. No weights were saved.

## 1. The plain answer

Three output channels are enough for 37 taught tasks: one number neuron (sums, counts, differences, positions), one yes-or-no neuron, and nine action slots (left or right, or one of the nine cells of three in a row), read by a rule the evaluator can state, plus three "answering here" neurons that say which channel is in use (14 output neurons in all). A network of two hidden layers of 128 neurons learned to use them with no program naming the channel: after learning it answered every taught question on an acceptable channel in all 10 runs, and learned all 37 tasks to every question right in 9 of 10 runs (the tenth run lacked two hard number tasks, remainders and a take-away game move). Merging everything on a single number neuron is worse (a perfect-play move for 24% of held-back three-in-a-row positions, against 84%), and the round-twelve fix of a task "stuck on a wrong channel" is a matter of how the answering neurons are taught: a reward that only asks "was the form acceptable" left no task on a wrong channel in 0 of 44 runs, against 8 of 44 runs when the reward also needs the value to be right. What is not solved: for tasks never taught, the channel follows the overlap of the instruction's words with taught sentences, and "Is a - b equal to c?" was sent to the number neuron every time.

## 2. What was designed and what was found

**Designed (by me, to be judged):** the three channels, their reading rules, "the channel in use is the one whose answering neuron is largest", exactly one acceptable channel for each kind of answer, and the three training schemes `right`, `form` and `full` (section 3). The formal text is `proposed_2b.md`.

**Found (measured):**

1. All 37 tasks (34 of the task bank, 2 left-or-right push tasks, three in a row) were learned on one network, with every taught question answered on its acceptable channel (tables 1 to 3).
2. One channel for every kind of answer fails on held-back game positions and learns yes-or-no tests more slowly (table 1 and 2).
3. Keeping ten fingers beside the number neuron (round twelve's set of forms) did not make learning slower in a way the 10 runs can show (table 4), and the stuck failure of finding Q4 appeared with fingers in 2 of 12 runs of the Q4 task set (table 6). It also appeared without fingers, on other tasks, in 3 of 12 runs, so dropping fingers does not fix it. Changing the reward does (table 6 and 7).
4. Shared learning costs more compute than separate networks, by formula (table 5). This is not a surprise to the owner's priorities (learning efficiency first), but the size is bad news: see table 5.
5. Tasks never taught: number and action tasks went to the right channel every time; yes-or-no tests that look like number tasks did not (table 3).

## 3. The scheme, exactly (what the code does)

**Network.** Inputs: the question's values in 9 slots (each divided by 7; three-in-a-row cells are +1 own piece, -1 other player's, 0 empty, seen from the player to move) and a bag of the words of the task's written sentence (the task bank's own sentence; for the push tasks and the game I wrote the sentence). Two hidden layers of 128 tanh neurons. 34,446 weights and biases. Adam, learning rate 0.003, four steps per round.

**Channels.** `number` (1 neuron, read as the value times 5, rounded), `yesno` (1 neuron, above 0 is yes), `act` (9 neurons, the largest is the slot chosen), `here` (3 neurons, the largest names the channel in use). The evaluator holds for each question the one acceptable channel (set by the kind of answer: whole number, yes or no, or choice among options), the true value (for a choice, the set of acceptable slots; for three in a row every move that keeps the value of perfect play, from an exact solver) and marks a question right if and only if the channel in use is the acceptable channel and the value read is true. A slot that is not a legal move is wrong; nothing is masked.

**Training schemes** (what differs between the arms; for every question shown a channel is sampled from the answering neurons; the channel's readout is taught the true value only when the sampled channel is acceptable):

| Arm | What teaches the answering neurons |
|---|---|
| `right` (round twelve) | REINFORCE (a reward-weighted update on the log probability of the choice) with reward 1 only if the answer was right |
| `form` | the same, with reward 1 if the sampled channel is acceptable, whether or not the value was right |
| `full` | the evaluator marks all three channels acceptable or not on every question; a sigmoid cross entropy |
| `fixed` | CONTROL, an outside hand: the program writes the channel from the task |
| `onech` | ABLATION: one number neuron for everything (yes 1, no 0, a slot is its index) and no answering neurons |

A **round** shows every taught question once, so the rounds until a task is first right on every question are its **exposures to learn** (showings of each question). The 37 tasks hold 1,180 taught questions (a quarter of the questions of every task with 16 or more questions were held back, and 150 three-in-a-row positions; 300 positions are taught). A run stops when all 37 tasks are right at once, or at 3,000 rounds.

## 4. The tables

**Table 1. Three channels, five arms, 10 runs each (seeds 13400 to 13409, experiment ch001).** All numbers are medians over runs unless a count is given. Shares of questions run from 0 to 1; 1 is best for every column except where a lower number is the point.

| Arm | Runs with all 37 tasks right at once | Rounds until all right at once | Taught questions answered on an acceptable channel | Same with the instruction words set to zero | Held-back questions answered right (mean over the 37 tasks) | Held-back three-in-a-row positions given a perfect-play move |
|---|---|---|---|---|---|---|
| `right` | 9 of 10 | 1,140 | 1.00 | 0.35 | 0.83 | 0.84 |
| `form` | 10 of 10 | 1,729 | 1.00 | 0.34 | 0.81 | 0.83 |
| `full` | 9 of 10 | 2,427 | 1.00 | 0.35 | 0.85 | 0.83 |
| `fixed` (outside hand) | 10 of 10 | 1,978 | 1.00 | 0.35 | 0.83 | 0.83 |
| `onech` (one number neuron) | 0 of 10 | never | not defined | not defined | 0.65 | 0.24 |

Notes. The runs that did not reach all 37 at once were short only of `rem3` (the remainder on division by 3) or `stones_move3` (how many stones to take): these two number tasks are hard for the number neuron in every arm (in `onech` they were not learned in 7 and 10 of 10 runs, in `right` in 1). That is not a channel failure. Setting the instruction words to zero drops the acceptable-channel share to 0.35, so the network does use the words to choose its channel. Held-back accuracy by kind in `right`: yes-or-no 0.94, action 0.92, number 0.72 (`onech`: number 0.85, yes-or-no 0.80, action 0.61): the number neuron alone does better on numbers held back and much worse on actions.

**Table 2. Exposures to learn, scheme `right` (rounds until a task is first right on every taught question, median over 10 runs, then median over the tasks of a kind).** Yes-or-no tasks (15): 122. Number tasks (19): 147, with `rem3` 1,056 and `stones_move3` 1,120 the slowest. Action tasks: left-or-right push toward a target 27, toward the middle 20, three in a row 95. The per-task table is in `c1_tables.md`. These numbers are not "tens", and no claim is made that they are low for the tasks involved; they are for 37 tasks in one network, all practised in every round.

**Table 3. Tasks never taught (13 tasks, scheme `right`, 10 runs pooled).** Share of the task's questions answered on an acceptable channel, with the instruction's words and with them set to zero; the share answered right.

| Never-taught task (kind) | Acceptable channel, with words | Without words | Answered right |
|---|---|---|---|
| a + b + c + d (number) | 1.00 | 0.41 | 0.43 |
| biggest of four (number) | 1.00 | 0.41 | 0.35 |
| how many of 3 switches on (number) | 1.00 | 0.09 | 0.26 |
| a x b x c (number) | 1.00 | 0.17 | 0.22 |
| what number is two before (number) | 1.00 | 0.32 | 0.00 |
| what number is three after (number) | 1.00 | 0.22 | 0.08 |
| are the three numbers all the same (yes-or-no) | 1.00 | 0.74 | 0.81 |
| are two inputs equal ("same", yes-or-no) | 0.93 | 0.88 | 0.45 |
| push away from the danger (action) | 1.00 | 0.07 | 0.00 |
| true if any of three inputs is true (yes-or-no) | 0.24 | 0.90 | 0.17 |
| is a + b equal to c (yes-or-no) | 0.01 | 0.71 | 0.00 |
| is a - b equal to c (yes-or-no) | 0.00 | 0.65 | 0.00 |
| pile of stones, can the player to move win (yes-or-no) | 0.00 | 0.57 | 0.00 |

Reading: every untaught number task and the untaught action task went to the right channel with the words and not without them, so the words steer the choice. Three untaught yes-or-no tests whose sentences share words with arithmetic tasks ("a + b", "a - b", "stones") went to the number neuron nearly every time, while with the words zeroed they went to the yes-or-no neuron more often (0.57 to 0.71): here the words hurt. The share answered right is low (an untaught task was never learned, so this is near chance, and for "push away" it is exactly the opposite of the true answer, as in round twelve). Summary figure over the 13 tasks: acceptable channel with words 0.75, without 0.44 (median over runs; the registered difference of at least 0.2 held, 0.31).

**Table 4. Does a second acceptable form (ten fingers) matter? (ch002, 10 runs each, seeds 13400 to 13409).** Four channels: number, fingers, yes-or-no, action; fingers accepted for any number task whose answers are all 0 to 10.

| Arm | Runs with all 37 right at once | Rounds until all right at once (median) |
|---|---|---|
| three channels, `right` | 9 of 10 | 1,140 |
| four channels, `right` | 10 of 10 | 1,456 |
| four channels, `form` | 10 of 10 | 1,712 |

The four-channel network was slower in 6 of 10 paired runs and faster in 4 (differences from -1,688 to +1,434 rounds), so the 28% difference of medians is not shown. In 9 of 10 runs every fingers-eligible task was answered on the number neuron; in 1 run 278 of 498 questions were on fingers. No "habit" of fingers appeared here. Registered prediction (fewer runs learn all, and slower) was refuted on the first part.

**Table 5. Learning compute, memory and exposures against 37 separate networks, one per task (ch003, seeds 13400 to 13404, medians over the 5 runs).** The shared network is arm `right`. Each separate network has the same two hidden layers (width as named), the same optimiser, an outside hand naming its channel (`fixed`), and is trained until its own task is right on every taught question. A separate network that had not learned its task by 3,000 rounds is counted at 3,000 rounds, which makes the separate cost smaller than the truth (2 to 4 of the 37 tasks per run, mostly `rem3` and `stones_move3`).

| Separate networks of width | Learning compute ratio (shared over separate; showings x weights x 6, by formula, not timed; above 1 means the shared network costs more) | Memory ratio (weights, shared over all separate; below 1 means shared is smaller) | Showings ratio (questions shown in all, shared over separate) | Geometric mean over tasks of (rounds until the task is first right in the shared network over rounds in its own network) |
|---|---|---|---|---|
| 128 | 8.7 | 0.045 | 5.3 | 1.8 |
| 32 | 39.8 | 0.44 | 2.5 | 0.72 |
| 16 | 56.4 | 1.15 | 1.4 | 0.47 |

So the shared network costs 9 to 56 times the learning compute of separate networks, because every task is shown in every round until the slowest is right, and the shared network's weights are 0.045 of 37 networks of the same width but about equal to 37 networks of width 16. The per-task exposure ratio says the shared network learns a task in fewer showings than a width-32 network of its own (0.72) and more than a width-128 network (1.8), and since it is shown the other tasks too the total is much larger. The registered prediction of a memory ratio below 0.3 against width 32 was refuted (0.44); the learning compute ratio above 1 was supported. Nothing is timed in seconds here (rule 9 of the ten questions fails).

**Table 6. The stuck failure of finding Q4, on the same 11 tasks (ch005, ch006; seeds 13420 to 13431, 12 runs per arm, up to 1,500 rounds).** "Wrong-channel task" is a task whose taught questions were nearly all answered on a channel that is not acceptable.

| Arm | Runs with a whole task on a wrong channel | Which tasks | Runs where a - b was first right on every question |
|---|---|---|---|
| four channels (with fingers), `right` | 3 of 12 | a - b (twice, once on fingers, once on yes-or-no), the bigger of two numbers | 10 of 12 |
| three channels, `right` | 3 of 12 | the bigger of two numbers (twice), at least two of three switches on | 12 of 12 |
| three channels, `form` | 0 of 12 | none | 12 of 12 |
| three channels, `full` | 0 of 12 | none | 12 of 12 |

**Table 7. The same, 32 fresh runs (ch007, seeds 13432 to 13463).**

| Arm | Runs with a whole task on a wrong channel | Which tasks | Runs with all 11 tasks right at once |
|---|---|---|---|
| three channels, `right` | 5 of 32 | the bigger of two numbers (4), count of 4 switches (1) | 27 of 32 |
| three channels, `form` | 0 of 32 | none | 32 of 32 |

Pooled over the independent runs (12 + 32 = 44 per arm): `right` 8 of 44, `form` 0 of 44; a two-sided exact test of two proportions gives p of about 0.006. The first prediction of ch005 (a - b learned in every run with three channels, not with four) was supported, but its lesson was wrong: the stuck failure moves to other tasks. With the 37-task bank no run had a wrong-channel task at all (table 1), so the failure is a small-task-set one so far.

**Table 8. Do three more taught yes-or-no tests of arithmetic fix the untaught routing? (ch004, seeds 13410 to 13419, 10 runs each).**

| Arm | Runs with all taught tasks right at once | Untaught yes-or-no tests (a - b equal to c; stones, can win; any of three) on an acceptable channel | answered right | All untaught tasks on an acceptable channel, with words | without words |
|---|---|---|---|---|---|
| base (37 tasks) | 9 of 10 | 0.04 | 0.02 | 0.85 | 0.38 |
| plus three taught tests (40 tasks) | 7 of 10 | 0.39 | 0.22 | 0.69 | 0.21 |

Teaching three arithmetic tests moved the untaught tests from 0.04 to 0.39 (prediction: 0.7, refuted) and made untaught number tasks worse (a + b + c + d from 1.00 to 0.38). So the routing is not fixed by a few more sentences; the words of "Is a - b equal to c" are still closer to number sentences than to the taught tests.

## 5. The rule of no outside hands: the ten questions (arms `right` and `form`)

1. Is the task named to the network only by values on its input neurons? **Yes** (the question and the words of its sentence).
2. Are the answer neurons used chosen by the network's own connections? **Yes** at answering time (the answering neurons). During learning the channel sampled is the network's own; the control `fixed` breaks this and is labelled.
3. Is every neuron switched off by a connection from another neuron? **Yes**, there are no switches; all neurons are always on.
4. Is every change while learning a written rule that runs by itself, with its compute counted? **Yes** for the weights (Adam); no neuron is added or removed. Compute is counted by formula only.
5. Is every setting the same for all tasks and fixed before the run? **Yes** (learning rate, steps per round, sizes).
6. Does the learner decide for itself when a task is learned? **No**: the program checks the evaluator's marking each round and stops the run (allowed for now by the ruling "the program says when a task begins and ends").
7. Is it ordinary framework code with automatic gradients, and is the trained network saved and loaded with the standard tools? **Partly**: PyTorch and autograd, yes; no network was saved or loaded.
8. After loading, does the network answer every task with nothing attached except the question and the instruction? **Not tested** (no saving); in the code the answer uses only these.
9. Is every claimed saving shown in seconds by running code? **No**: ratios in table 5 are by formula; the shared runs were timed (median 14 seconds for 37 tasks, scheme `right`) but the separate networks were not.
10. Were the separate networks given the same rules, and was it said whether a person picked their inputs or sizes? **Same optimiser and rules; a person picked the widths 128, 32, 16 and the channel of each (the `fixed` control)**; said above.

**Outside hands declared, and what would remove each:**

| Outside hand | What would remove it |
|---|---|
| The evaluator writes the true value on the channel the network sampled, when that channel is acceptable (all schemes) | a learner that finds the channel from right or wrong alone, with the value learned afterwards from the question's answer in the channel it itself picked; scheme `right` is nearest, and is not reliable |
| Scheme `form`: a bit "this form is acceptable" for the sampled channel; scheme `full`: the bit for all three channels | the same; or the bit coming from the network's own prediction error across channels |
| The kind of each task's answer is held by the evaluator (one acceptable channel per kind) | this is the evaluator's job by the rules of section 2b; it is not an outside hand on the network |
| The program stops the run when all tasks are right | a rule inside the system (section 0 ruling allows it for now) |
| The game's right moves come from an exact solver | the game's own outcome learned by play (not done here) |
| The sentences of the push tasks and the game were written by me; the others are the task bank's | sentences written by the task's own teacher with the rest of the bank; there is no check of how "natural" they are |
| `fixed` control: the program names the channel from the task | not to be used except as a control |

## 6. The rule that tasks must be true

All 34 bank tasks have right answers computed by the bank's own code and checked there (`growing_networks/work/taskbank/check_bank.py`). The two push tasks are true by definition of left and right (a ball at position p is pushed right if the target is above p). The game labels come from an exact solver of three in a row: a move is right if it keeps the value of perfect play. No control with false answers was used in any arm.

## 7. How sure I am

- **Sure (many runs, large gaps):** three channels do the 37 tasks with every taught question on an acceptable channel; one number neuron for everything is much worse on held-back game positions (0.24 against 0.84, 10 runs each, no overlap of runs).
- **Fairly sure:** `form` is more reliable than `right` at choosing the channel (0 of 44 against 8 of 44, p about 0.006); I did not run `form` against `right` on a very small number of tasks (2 or 3) nor on a bigger bank than 37, and the effect may depend on how few sentences the network has seen.
- **Not shown:** that fingers hurt (4 of 10 runs went the other way); that the choice is understood and not word-matching (table 3 shows it is word-matching); that shared learning is cheap (it is 9 to 56 times dearer than separate networks, by formula).
- **A caution on the numbers of table 1:** "rounds until all right at once" is dominated by two hard tasks, `rem3` and `stones_move3`, in every arm; comparisons between arms on that number are comparisons on those two tasks.
- **Seen before registering:** one pilot run per arm on seed 13490 (never reported). ch004, ch006 and ch007 were written after seeing earlier results of mine, and say so. The untaught table 3 of ch001 was seen before ch004 was written.

## 8. What I would do next

1. Test scheme `form` against `right` on a growing bank (add tasks and see whether wrong-channel tasks appear as the bank is taught in the simple-first order) and with the channel chosen by a network that has frozen layers.
2. Give the sentence's first word its own input position and teach many more sentences of each kind; the untaught routing fails on word overlap (table 3, table 8).
3. A pointer channel instead of nine fixed action slots (idea i406) so the number of answer neurons does not grow with a board; and a query-style variant (idea i407).
4. Move the score of tasks like remainders to a channel read in another way (digits), since these two tasks hold up every comparison.

## 9. The command that would show me wrong (under ten minutes, other random starts, no registered file overwritten)

```
taskset -c 4 env OMP_NUM_THREADS=1 .venv/bin/python growing_networks/work/channels/run_c.py x1 right,form 13470,13471,13472,13473,13474,13475,13476,13477,13478,13479 && .venv/bin/python growing_networks/work/channels/analyze_c.py x1
```

It writes only `growing_networks/work/channels/results/x1.jsonl` (delete it afterwards), runs both schemes on the 11-task set on 10 new starts, and prints the number of runs with a whole task on a wrong channel. The claim is wrong if `form` shows any such run in 10 and `right` none, or if `form` shows more than `right`.
