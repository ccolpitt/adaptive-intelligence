# 20261216 Handoff, round twelve: `outputs` (can a network choose its own form of answer?)

Written 2026-12-16 about 01:00 UTC. All numbers below were obtained on 2026-12-16 between 00:15 and 00:55 UTC, on logical
core 8, in PyTorch, with the seeds named in each table. Code: `growing_networks/work/outputs/` (`chan.py` the network,
the four channels and the evaluator; `run_main.py` experiments o1 to o3; `run_o4.py`; `run_o5.py`; `tables.py` prints the
tables from `results/main.json`). Nothing is running. No weights were saved.

## 1. The plain answer

Yes, in a small case. A network that was given four output forms (one number neuron, ten finger neurons, one yes-or-no
neuron, a left-or-right pair) and was rewarded only by an evaluator that knows which forms are acceptable for each task
learned 11 taught tasks and answered on an acceptable form for all of their questions in 4 of 6 runs (10 of 11 tasks in the
other 2), and it chose an acceptable form for 3 tasks it was never taught in all 6 runs. But the choice is made from the
words of the instruction, it is a habit of the whole network and not of each task (when a number or fingers would both do,
5 runs of 6 put every such task on fingers), and with ten untaught tasks the choice was acceptable for only 70% of the
yes-or-no questions, so the claim "the network understands what form an answer should take" is not yet shown.

## 2. The channels and the evaluator, exactly

**Channels** (all present at all times; 18 output neurons after two hidden layers of 128 tanh neurons):

| Channel | Output neurons | How it is read |
|---|---|---|
| number | 1, linear | the value times 5, rounded to a whole number |
| fingers | 10, sigmoid | the count of neurons above 0.5 |
| yes-or-no | 1, sigmoid | above 0.5 means yes |
| action | 2 (left, right) | the larger of the two |
| "I am answering here" | 4, one per channel | the highest one names the channel the answer is read from |

**Inputs.** The question's numbers (each divided by 7, up to four slots) and a bag of words of the written instruction (a 1
for each word that occurs in the task's sentence; the words are lower-case words and the symbols + - x < = > and single
digits). The instruction is the task's sentence from the task bank, for example "What is a + b?" or "Is the first number
smaller than the second?". For the two new action tasks I wrote the sentences ("A ball is at position a and a target at
position b. Push left or right to move the ball toward the target?"). The sentence is a description, as the rule of no
outside hands needs, but its words also say what kind of answer is wanted ("What is" versus "Is" versus "push left or
right"), as a person's instruction would. That is exactly the information the network is meant to use, and it is why the
untaught-task result (section 4, table 5) is only as strong as the overlap of words.

**Evaluator** (`chan.Evaluator`). For each task it holds the set of acceptable forms:

| Kind of true answer | Acceptable forms |
|---|---|
| whole numbers, all between 0 and 10 | number, or fingers |
| whole numbers, any is negative or above 10 (a - b; a + b + c + d) | number only |
| yes or no | yes-or-no only |
| left or right | action only |

It marks a question right when the channel the network answered on is acceptable and the value read from that channel equals
the true value. It never says which channel to use.

## 3. The training signal (chosen arm), exactly

For every question shown (an exposure):

1. The network's own "answering here" neurons give a probability to each channel (softmax). One channel is sampled from them.
   The choice, and its randomness, belong to the network.
2. The evaluator writes the true value in the form of the sampled channel when that form can carry it (a count on fingers, a
   number on the number neuron) and the sampled channel is acceptable. Then that channel is trained to give the value
   (squared error for number, cross-entropy for the others), and only that channel. If the form cannot carry the value or
   is not acceptable, no value is given to that channel.
3. The evaluator gives a reward of 1 if the answer on the sampled channel was right, else 0. The "answering here" neurons
   get the REINFORCE update: (reward minus the batch mean reward) times the log probability of the sampled channel.

So the network is never told "use fingers". What leaks, and I say so plainly: the reward for an unacceptable channel is 0 and
no value is written to it, which is information about which forms are acceptable; that is what an evaluator that knows the
acceptable forms must give, and it is given only through the network's own sampled choice.

**Control arms (labelled; they break the rule of no outside hands, answer neurons chosen by the program from the task):**
`fixed_number` and `fixed_fingers`. The program looks up the task, trains that channel with the true value on every
question, and trains the "answering here" neuron toward it. For tasks where number and fingers are both acceptable,
`fixed_number` uses number and `fixed_fingers` uses fingers.

## 4. The tables

Setting (all arms): 11 taught tasks, 6 random starts (seeds 12700 to 12705), 600 rounds. A **round** shows every training
question of every taught task once, so the number of rounds to learn a task is its **exposures to learn** (showings of each
question). A quarter of the questions of each task with 16 or more questions were held back from training (seeded by the run).
A task is **learned** when every training question is answered right (first round at which this holds). The network is the
same size in all arms: 26,770 weights and biases.

**Table 1. Exposures to learn each taught task, median over 6 runs** (lower is better; "x of 6 never" means that many runs
had not learned the task by round 600).

| Task (acceptable forms) | Chosen channel | Program fixes the channel, number where both are acceptable | Program fixes the channel, fingers where both are acceptable |
|---|---|---|---|
| a + b (number or fingers) | 35 | 62 | 42 |
| how many of 4 switches are on (number or fingers) | 41 | 35 | 39 |
| a + b + c (number or fingers) | 60 | 56 | 78 |
| the bigger of two numbers 0 to 7 (number or fingers) | 116 | 67 | 143 |
| a - b (number only) | 49 (2 of 6 never) | 149 | 32 |
| is a smaller than b (yes-or-no) | 23 | 29 | 41 |
| are a and b equal (yes-or-no) | 128 | 120 | 154 |
| odd number of three switches on (yes-or-no) | 228 | 229 | 190 |
| at least two of three switches on (yes-or-no) | 88 | 210 | 85 |
| push toward the target (action) | 22 | 23 | 27 |
| push toward the middle (action) | 13 | 9 | 12 |

Mean over the 11 tasks of those medians (a run that never learned a task counted as 601): 73 (chosen), 90 (number), 76 (fingers). Rounds until all 11 tasks were learned, median
over runs: 255 (chosen, 2 of 6 runs not within 600, so this median averages the 3rd and 4th of six values 181, 203, 252, 258,
never, never), 229 (number), 191 (fingers). Training compute (multiplications and additions, counted by formula
examples x 6 x weights, not timed): 294 questions per round x 6 x 26,770 = 4.7 x 10^7 per round, so 1.2 x 10^10 (chosen),
1.1 x 10^10 (number), 0.9 x 10^10 (fingers) to learn all 11 tasks. Compute per round is the same in all arms by design.

**Table 2. Did the chosen-channel network answer on an acceptable form?** (share of all questions, taught tasks,
training and held-back questions together)

| Run (seed) | 12700 | 12701 | 12702 | 12703 | 12704 | 12705 |
|---|---|---|---|---|---|---|
| Share on an acceptable channel | 1.00 | 0.90 | 0.90 | 1.00 | 1.00 | 1.00 |
| Tasks learned of 11 | 11 | 10 | 10 | 11 | 11 | 11 |

The 0.90 runs are the two where a - b was partly answered on fingers (see table 4).

**Table 3. When number and fingers are both acceptable (a + b, switches on, a + b + c, bigger of two).** Which channel
each run chose, and how well the held-back questions were answered (share of held-back questions of those four tasks
answered right, from 0 to 1, 1 is best).

| Arm | Runs that put these four tasks on number | on fingers | Median held-back accuracy over runs | Median exposures to learn (median over the four tasks, then over runs) |
|---|---|---|---|---|
| Chosen | 1 of 6 (seed 12703) | 5 of 6 | 0.92 | 50 |
| Program fixes number | 6 of 6 (by the program) | 0 | 1.00 | 59 |
| Program fixes fingers | 0 | 6 of 6 (by the program) | 0.94 | 61 |

Every run put all four of these tasks on the same channel: the choice is a habit of the network, not decided task by task.

**Table 4. The failure on a - b** (it accepts only the number form, because it can be negative). Chosen-channel network:
learned within 600 rounds in 4 of 6 runs (seeds 12700 to 12705). Fresh seeds 12720 to 12725, 1500 rounds (experiment o5): learned
in all 6, at rounds 32 to 153. Extra check, not registered: seeds 12701 and 12702 again with 1500 rounds: 12702 learned it at
round 805, 12701 never (still answering it on fingers). So over 12 runs, 3 were slow or stuck on a task for which the form it
had settled on for other tasks was not acceptable.

**Table 5. Tasks never taught (instruction words only).** Seeds 12700 to 12705, the chosen-channel network, three untaught
tasks. Share of the task's questions answered on an acceptable channel (1 is best; always picking one channel at random
would give 0.5 for the number task and 0.25 for the others), and share answered right.

| Untaught task (acceptable forms) | Acceptable channel, all 6 runs | Right, median over runs |
|---|---|---|
| a x b (number or fingers) | 1.00 | 0.19 |
| second number is exactly one more than the first (yes-or-no) | 1.00 | 0.67 (answering "no" every time would give 0.89) |
| push away from the danger (action) | 1.00 | 0.00 (it answers as for "toward the target", which is the opposite) |

**Table 6. Ten untaught tasks, with and without the instruction words (experiment o4).** Fresh seeds 12710 to 12715, the
same network trained as in table 1 (chosen arm), then each untaught task put to the trained network twice. Share of
questions answered on an acceptable channel, median over runs of the mean over the tasks of a kind.

| Kind of untaught task | Tasks | With the instruction | With the instruction words set to zero (control) |
|---|---|---|---|
| Number (4) | a x b; a + b + c + d; biggest of three; how many of 3 switches on | 0.88 | 0.53 |
| Yes-or-no (5) | second is one more than first; is a at least as big as b and c; is a between b and c; all three switches off; are a and b at most 1 apart | 0.70 | 0.37 |
| Action (1) | push away from danger | 1.00 | 0.00 |
| All ten | | 0.80 | 0.42 |

The yes-or-no result is driven by "is a at least as big as both b and c?" (acceptable in 0 to 41% of questions in every run:
the network spread it over all four channels) and by "is a between b and c?" (6% to 100% by run). "All three switches off" and
"second is one more than the first" were right on the form in every run. The number result is driven by a + b + c + d: its
answers go up to 12, so only the number form is acceptable, and the 3 runs that had put the adding tasks on fingers also put
this task on fingers and got 0.00. In the 3 runs that used the number form, a + b + c + d (never taught) was answered right for 70%,
87% and 94% of its questions, which is the rule of sums carrying over (consistent with finding P6). Share answered right over all ten untaught tasks (median over runs of the mean over tasks): 0.35 with the words, 0.13 without (low is expected: most of these rules were never taught).

## 5. Findings, with the verdict of each registered experiment

Predictions were written before any of these runs (records in `growing_networks/records/experiments.jsonl`).

| Experiment | What was predicted | Verdict | What happened |
|---|---|---|---|
| `o1-choose-own-channel` | Chosen network answers on an acceptable form at least 0.9 of the time (median), learns at least 9 of 11 tasks, fixed learns at least 10, and chosen needs more exposures than fixed-number | **refuted** (one of four parts: it did not need more exposures) | Three parts held (1.00; 11; 11). Median exposures over tasks: 46.5 chosen against 60.5 fixed-number. Because the choosing network put the number tasks on fingers and a - b alone on the number neuron, a - b stopped sharing one output neuron with three other number tasks and was learned in 32 rounds instead of 149 (a hypothesis, not tested: sharing one output neuron makes tasks interfere) |
| `o2-number-or-fingers` | Chosen network mostly picks number; fingers need more exposures; fingers generalise worse | **refuted** (the network picked fingers in 5 of 6 runs) | Number generalised better (held-back 1.00 against 0.94) and fingers needed slightly more exposures (61 against 59, a difference too small to count). Why fingers were picked is not explained |
| `o3-untaught-tasks` | Channel acceptable (at least 0.9), value mostly wrong (at most 0.5) | **supported** | Table 5 |
| `o4-ten-untaught-tasks` | Acceptable at least 0.9 for each of three kinds; words matter; values mostly wrong | **refuted** (two of five parts; words matter and values mostly wrong held) | Table 6 |
| `o5-nsub-slow-or-stuck` | All learned a - b by 1500, and at least one needed over 600 | **refuted** (the second part) | All 6 learned a - b by round 153; the old failures did not recur on fresh seeds, but in a rerun of the old seeds one was stuck through round 1500 |

Findings in plain words (2026-12-16):

1. **A network can be left to choose its output form, and the cost in exposures was small here.** With the evaluator giving
   only a verdict and the true value in the chosen form, the choosing network learned the 11 tasks in a median of 46.5
   rounds per task against 60.5 for the program-fixed number network, and in 4 of 6 runs it learned all 11.
2. **The choice is a habit shared by tasks of one kind, set early.** Every run put the four number-or-fingers tasks on the
   same channel, and 5 of 6 picked fingers. When a task needs the other form (a - b, a + b + c + d) the habit can carry over
   to it and fail, sometimes for over a thousand rounds.
3. **Instruction words matter, and carry most of the choice.** With the words set to zero the acceptable share fell from
   0.80 to 0.42 over ten untaught tasks. With them it is still only 0.70 on yes-or-no tasks whose words are unlike taught
   ones.
4. **Untaught tasks: the form can be right and the value wrong.** Only rules that were taught or that follow from taught
   rules (sums) gave right values.

## 6. Proposed text for `wiki/Formal definitions.md` (new section 2b, "Output channels and the evaluator")

> **Channel.** A *channel* is a named group of output neurons with one fixed way of being read (the *reading rule*), which
> turns the activations of the group into a plain value: a whole or decimal number (one neuron, read as the value), a count
> (a row of $m$ neurons, read as how many are above one half), yes or no (one neuron), or one of a fixed set of actions (one
> neuron per action, read as the largest). Every network has a fixed list of channels and one *answering neuron* per channel.
> The network's **answer** to a question is the value read by the reading rule of the channel whose answering neuron is
> highest. Which channel that is belongs to the network: no program may name it from the task.
>
> **Acceptable form.** For a task $T$, the *acceptable forms* $\mathcal{F}(T)$ are a set of channels, fixed by the kind of
> true answer the task has: a set that can be written by the channel's reading rule without loss (a count of 7 can be
> written on ten fingers and not on yes-or-no; a count of 12 cannot be written on ten fingers; a negative number cannot be
> written on fingers). $\mathcal{F}(T)$ may hold more than one channel.
>
> **Evaluator.** The *evaluator* holds $\mathcal{F}(T)$ and the true answer $y$ of each question. It marks an answer *right*
> if and only if the channel answered on is in $\mathcal{F}(T)$ and the value it reads equals $y$. It never says which channel
> to use. During learning it gives the network only (a) whether the answer on the channel the network itself picked was right,
> and (b) the true value written in the form of that channel, when the channel can carry it. Accuracy, exposures to learn and
> the qualities of section 2a are all computed with this marking. An answer on a channel outside $\mathcal{F}(T)$ is wrong
> even when its number is the true one.

## 7. The rule of no outside hands (the ten questions of section 0), chosen-channel arm

| # | Question | Answer |
|---|---|---|
| 1 | Is the task named to the network only by values on its input neurons? | Yes: the question numbers and the instruction words |
| 2 | Are the answer neurons chosen by the network's own connections? | Yes in the chosen arm. No in the two fixed arms (controls) |
| 3 | Is every switched-off neuron switched off by a connection? | Not applicable: no neuron is switched off |
| 4 | Is every change while learning a written rule that runs by itself, compute counted? | Yes: one rule, gradient steps plus the reward update; no neuron is added, removed or locked. Compute counted by formula |
| 5 | Is every setting the same for all tasks and fixed before the run? | Yes (600 rounds, rate 0.003, 4 steps per round). The round budget was changed from 200 to 600 after one pilot |
| 6 | Does the learner decide for itself when a task is learned? | No. The program runs a fixed number of rounds and records when each task first was right |
| 7 | Ordinary framework code with automatic gradients, saved and loaded with standard tools? | Automatic gradients yes; I did not save or load a network |
| 8 | After loading, does it answer every task with nothing attached? | Not tested. The reading rules of the channels are part of the definition of a channel |
| 9 | Is every saving shown in seconds by running code? | No saving is claimed in seconds. Compute is a formula count |
| 10 | If separate networks are the comparison, same rules, and did a person pick sizes? | Not applicable: the comparison is between ways of choosing the channel on one network, not against separate networks. A person chose the size (2 x 128) and the channel set |

The program does say when a question starts and ends and which task's question is shown next (allowed, ruling of 15 December).

## 8. The rule that tasks must be true

All answers are true. Bank tasks come from `growing_networks/work/taskbank/bank.py`. The three tasks I added are true by the
meaning of the words: "push toward the target" (right if the target is further right, else left), "push toward the middle"
(left if the position is 4 or more on positions 0 to 7), "push away from the danger" (the opposite of toward). The two
control arms (program fixes the channel) teach the same true answers, so they are not controls with made-up answers.
No task had an untrue answer.

## 9. How sure I am

- **Chosen versus fixed learns about as fast, here.** Six runs, one network size, one learning rate, tasks with at most 64
  taught questions: the ordering of arms on exposures could change with others. I did not tune the choosing network's reward rule.
- **The preference for fingers is not explained**, and it may come from the early random start of the answering neurons plus
  the easier training of ten small targets; I did not test it.
- **The words carry the form.** The untaught-task result mostly shows that words shared with taught tasks pull the choice.
  A test where the wording is unhelpful (the same kind of answer asked in a sentence unlike any taught one) was not done.
- **Interference between tasks sharing one output neuron** is a hypothesis from one comparison (a - b learned in 32 rounds with
  its own channel against 149 sharing).
- The two registered main-script edits after o1 was run: `run_main.py` got one added line (`r.pop("net", None)`) and
  `chan.py` got a switch (`CHAN_EXT`) and returns the trained network; neither changes the results of o1 to o3. The
  registered fingerprint of `run_main.py` therefore differs from the file now.

## 10. The one command that would show this wrong (about 4.5 minutes)

```
OMP_NUM_THREADS=1 taskset -c 8 .venv/bin/python -W ignore growing_networks/work/outputs/run_main.py --dry --seeds 12790,12791,12792
```

It registers nothing, writes only `results/dry_12790_12791_12792.json`, and leaves nothing running. It would show me wrong if, on
other starts, the choosing network fails to learn most tasks, or needs clearly more exposures than the program-fixed number
network (the first would break findings 1 and 2, the second finding 1).

## 11. What I would do next

1. Make the choice per task and not per network: for example give each task's instruction a way to switch which channel is
   trained, then test whether a - b and a + b + c + d stop failing.
2. Test wording that is unlike taught wording for the same kind of answer, to see whether the network reads meaning or words.
3. Let the evaluator accept more forms per task (for yes-or-no: also the action pair "right" for yes) to see whether it keeps one habit.
4. Count the cost to answer when all four channels are read, against one channel, in seconds.
