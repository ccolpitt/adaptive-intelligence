# 20261213 What we have found so far: a draft report

Corrected on 16 December 2026; the corrections are marked in the text.

Each correction is one sentence in italics that begins "Corrected 16 December 2026" and says which of two kinds it is. "The agent was wrong" means a later check on other random starts, or a fairer comparison, gave a different result. "The agent made an assumption that does not hold, and more investigation is needed" means the number stands but rests on something now in doubt. Section 8 lists what is new since 13 December and the owner's rulings of 15 December. Section 9 says what is already published.

*Note added by the coordinator after this draft was written: finding N4 (round nine) changes result 1. Against separate networks that are grown from small with a warm-up, which are about half the cost of the fixed-size ones used below, the shared network costs 2.0 to 2.55 times as much on the bracket tasks. The saving in training steps still holds. Result 1 has now been rewritten with that in it (16 December 2026).*

*Draft for the project owner to edit. Written on 13 December 2026 from
`wiki/Findings.md`. Every claim carries a finding number such as K1 or
M4, so a reader can look up the evidence in that file. The experiments were run on 12 to 14 December 2026; the corrections of 16 December draw on findings N4, O1 to O3 and P1 to P7. Finding numbers that begin with B (B1 to B8) are not the bracket tasks B1 to B4; where the two could be confused, the text says "finding" or "bracket task".*

---

## 1. The aim

The project owner's aim is an intelligence that does not need a large
language model, that learns each new skill faster than the one before, and
that is efficient.

We work toward it in small steps that can be measured exactly. This report
describes what has been measured so far. It reports results that went
against our expectations as plainly as the ones that went with them.

The short version of where things stand:

- One small network can be taught many tasks one after another and keep
  every one of them, and it stores fewer numbers than a separate network
  for each task. Whether it costs less compute to teach depends on what it
  is compared with (section 4, results 1 and 2). Against separate networks
  of a fixed size, tuned by hand, it cost 0.62 to 0.85 times as much
  (below 1 is good). Against separate networks that start small, grow when
  stuck and begin with a short warm-up, which are the cheapest we know, it
  cost 2.0 to 2.64 times as much (bad). Only a rule that shares neurons
  where a quick test says to brought it to 0.85 to 0.88 times, narrowly,
  on the four nested bracket tasks. *Corrected 16 December 2026: the agent was wrong.* The 13 December draft said
  the single network cost less compute than separate networks, by about a
  third; findings N4 and O1 (a fairer comparison) found 2.0 to 2.64 times, and finding P1
  restored a narrow saving. *Corrected 16 December 2026: the agent made an assumption that does not hold, and more investigation is needed.* Every compute figure here is a
  count added up by a formula, none was timed on running code, and in most
  of these experiments the program picks the answer neurons by the task's
  name; this breaks the owner's rule of no outside hands (finding P4).
- A network can answer tasks and questions it was never shown, but only
  when a person has written the task or the answer in a suitable form, or
  has given the network a part built for the job (result 3).
- Several earlier hopes failed. The table in section 6 lists them.
- On 15 December 2026 the owner ruled that every task a learner is taught
  must be true, that the number of showings of each question needed to
  learn (the exposures) must be reported, that learning is judged by its
  quality and not only by "every question right", and that answering more
  cheaply than separate networks is no longer required (section 8).

## 2. Words used in this report

The report assumes you know what a neural network is. These are the terms
this project uses, with the meaning they have here.

- **Neuron.** One artificial unit of a network. A **hidden neuron** is a
  neuron between the inputs and the answer; "the network has 64 neurons"
  means 64 hidden neurons. The number of hidden neurons is our measure of a
  network's size. (Earlier versions of this report said "node".)
- **Weight.** The number on a connection between two neurons. Training
  mostly means changing weights.
- **Activation function.** The curve a neuron applies to its summed input.
  Three are used: tanh (between -1 and +1), sigmoid (between 0
  and 1) and ReLU (zero for a negative total, otherwise the total itself).
- **Skill, task, question.** A **skill** is a family of related tasks. A
  **task** is one member of the family. A **question** is one set of inputs
  with its right answer. For example, true-or-false logic on two inputs is
  a skill, "A and B" is one task in it, and "A is true and B is false, so
  the answer is false" is one question.
- **Learned.** A task is learned when every one of its questions is
  answered correctly. Every task here lists all of its questions, so this
  is checked exactly.
- **Mastery.** The share of questions answered correctly on tasks of a
  skill that were **held back**, meaning kept out of training and used only
  for testing. Mastery belongs to a skill, not to a task.
- **Run.** One training of a network from a random start. "Ten of ten runs"
  means the experiment was repeated ten times from different random starts.
- **Work.** The cost of running and storing a network. **Compute** is the
  number of multiplications and additions actually performed, in training
  and in testing. **Memory** is the number of stored numbers. They are
  combined with weights of 60 to 40, each measured against a reference run
  of the same experiment. A part of a network that does not fire (outputs
  zero) costs nothing in this count. Unless a sentence says otherwise, the ratios in this
  report compare compute only. *Corrected 16 December 2026: the agent made an assumption that does not hold, and more investigation is needed.* "A part that does not fire costs nothing" is a count on paper, not a measured
  time. Finding P4 (14 December 2026) found that no compute figure in the
  project had ever been timed on running code, and that in one test, skipping
  the neurons that were switched off took 1.14 times the seconds of computing
  everything. What is in doubt is every ratio in this report that depends on
  this count; where a stopwatch figure exists the text says so.
- **Learning compute ratio** (this report's first version called it "the
  one-network ratio"). The compute of teaching N tasks one after another to
  a single network, divided by the compute of teaching each task to its own
  network. Both sides count everything: training, practice on old tasks,
  tests, and failed attempts. A ratio below 1 means the single network was
  cheaper to teach, which is good. Every task must be right on every
  question for a run to count. Two more ratios are used where named. The
  **answering compute ratio** is the compute to answer one question on the
  shared network divided by the same on the separate network for that task;
  below 1 is good. The **memory ratio** is the numbers the shared network
  stores divided by the numbers all the separate networks store together;
  below 1 is good. These are three different numbers and are never called
  by one name.
- **Open weights, frozen weights.** With open weights, learning a new task
  may change anything in the network. With frozen weights, the connections
  into neurons that old tasks rely on are fixed.
- **Mixed lessons.** While a new task is being learned, each step also
  trains the few old tasks that are currently doing worst. (The literature
  calls this rehearsal.)
- **Nested tasks.** Tasks in which each contains the one before it. The
  four bracket tasks B1 to B4 are the main example: expressions with
  brackets, where B1 has 27 questions, B2 has 243 and B3 has 486.
- **The task ladder.** Sixteen tasks, easiest first: copy, not, and, or,
  same, different, a three-term expression, equal, less, one more, add, a
  calculator task, and the four bracket tasks.
- **Gate.** A connection that multiplies a neuron's output instead of adding
  to it. A **hard gate** is exactly 0 or 1 (or -1, 0, +1). A **product
  neuron** outputs the product of two weighted sums of its inputs. Neurons
  that multiply are published under other names (product units, sigma-pi
  units, quadratic neurons, gated linear units); they are a known extension,
  not our invention. What is ours is the measured size reduction on our
  tasks and the growth rule that picks them. A
  **softmax group** is an activation function applied to a group of neurons
  so that their outputs add up to one.
- **Separate networks.** The comparison side of the ratio: one network per
  task, each with the size and learning rate that make it cheapest.

## 3. How the work is done

**Small networks and exact tasks.** Most experiments use networks of a
few neurons to about 128 hidden neurons, and tasks whose questions can all be
listed. That makes "learned" an exact statement, and a run takes seconds
to minutes, so we can repeat each experiment ten or more times. The
exception is Connect Four, where a network of 764,872 weights plays a
real game (section 5).

**Experiments are registered before they run.** Each one states its
question and a prediction that a program can check, then runs, then gets a
verdict computed by a program: supported, refuted, or inconclusive. A
refuted prediction often means the guess was wrong and the experiment was
fine. The measured result is what we report.

**A coordinator repeats one headline of each result.** The agents that run
experiments are AI sessions, each owning one question. A separate
coordinator session re-runs one headline number of each result on runs the
agent did not use, and sometimes re-checks how the comparison was made.
Each finding says whether this was done. Findings are graded **solid**
(several experiments of ten or more runs, repeated by someone else),
**fair** (one well-run experiment, or several small ones that agree) or
**thin** (few runs or one agent's code only).

**What the repeating caught.** These are the corrections so far.

- The first reported cost of one network learning the four bracket tasks
  was 0.71 of the separate networks (K1). The coordinator found that both
  sides had used one learning rate, 0.03, which suited the one network
  better. With each side at its own best rate the ratio was 0.85, and 3 of
  10 runs came out above 1.
- The first whole-ladder ratio of 0.85 (L4) was later set against separate
  networks that were allowed product neurons. They became as cheap as the
  one network, and the ratio was about 1 (M4).
- The Connect Four champion's score of 0.705 was the best of 220 tries
  on the openings used to pick it. On 120 openings it was never chosen on
  it scores 0.600 (G1).
- Several early numbers were overstated: the damage from plain training
  (an ordering mistake accounted for about 84% of it, H1), the cost of a
  schedule (it had left out its tests), and a prediction that near-perfect
  play was "days away" (G3).
- Single Connect Four runs mislead. Four runs of one design ranged from
  0.077 to 0.219 (K7), so every later comparison there uses at least four
  runs per design.
- A first repeat of a fixed-size experiment disagreed with the original on
  one of three new runs (A5), and a held-back-sums figure moved between
  0.47 and 0.62 across sets of runs (K2). Both findings say so.
- One network for the four bracket tasks first cost 0.71 of the separate
  networks (K1), then 0.85 against fairly tuned fixed-size ones, then 2.0 to
  2.64 times against separate networks grown from small with a warm-up (N4,
  O1, found 13 December 2026, about 21:04 and 22:55 UTC), then 0.85 to 0.88
  times once a quick test decided where to share (P1, 13 December, about
  23:45 UTC). Each change came from making the comparison fairer or the
  learner better.
- An audit of all 85 findings against the owner's rule of no outside hands
  (P4, 14 December 2026, about 00:28 UTC) found 20 that break it when the
  network answers, mostly because the program picks answer neurons by the
  task's name. It also found that no compute figure had been timed. Three of
  four main results did not carry over when rebuilt as one plain PyTorch
  program; the one program had no rule for when to share, so this says the
  results do not carry over by themselves, not that the ideas are wrong.
- The held-back score of the grown network on sums (0.35 to 0.46, M2) equals
  the score of the shortcut "a + b is the same as b + a" (0.38 to 0.46), so
  it does not show that the network learned arithmetic (the `sources`
  note of 13 December 2026, point 8).

## 4. The results that matter most

### Result 1. One network can learn tasks one after another and keep them all; whether it costs less compute to teach than separate networks depends on which separate networks it is compared with (K1, L4, M4, N4, O1, P1, P2, P4)

*Corrected 16 December 2026: the agent was wrong.* The 13 December heading said one network could learn the tasks for
less compute than separate networks when each task contains the one before.
That holds only against separate networks of fixed size and not against the
cheapest ones; see the paragraphs marked below and the new paragraphs after
the section "A correction, and a better comparison".

**What was done.** One network was taught tasks in order from easy to
hard, with open weights, mixed lessons, and no further training on a task
once it was learned. Its total compute was compared with one network per
task, with both sides tuned the same way.

**Four bracket tasks (K1).** The ratio was 0.71 on ten runs (range 0.59 to
0.90), 0.74 on ten more, and 0.73 on ten runs the coordinator chose. All
four tasks were right on every question in every run. With each side at
its own best learning rate the ratio was 0.85, below 1 on 7 of 10 runs
(see section 3). The one network held 2,168 weights against 8,739 for the
four separate networks.

*Corrected 16 December 2026: the agent was wrong.* The ratios of 0.71 to 0.85 compared the one network with separate
networks of a fixed size. Finding N4 (13 December 2026, about 21:04 UTC)
compared the same learner with separate networks grown from small and given
a warm-up of a few training steps, which cost about 0.63 times the fixed-size
ones. Against those, the one network cost 2.0 times as much (bad), 2.55 times
on the coordinator's five other random starts, and finding O1 (about 22:55
UTC) gave 2.64, and 2.45 on the coordinator's ten other starts. Against
fixed-size separate networks with one hidden layer the same recipe cost 1.23
to 1.36 times. The saving in training steps survives: bracket task 3 needed
70 to 80 steps on the shared network against 475 to 525 alone (N4).

**The whole ladder of 16 tasks (L4).** One network with 64 hidden neurons,
taught the 16 tasks in order, cost about 0.85 of 16 separate networks:
below 1 on 33 of 40 runs, with the coordinator's 20 runs giving a median
of 0.86 (range 0.58 to 1.21, below 1 on 16 of 20). It stored 5,086
weights against 14,372 (0.35 times). Every task was right on every
question in all 40 runs. The ratio on this ladder fell as the learner
improved: 5.7, then 2.2, then 1.03, then 0.85.

*Corrected 16 December 2026: the agent was wrong.* Finding O1 (13 December 2026, about 22:55 UTC) taught the same 16 tasks
to one grown shared network and compared it with separate networks grown from
small with a warm-up: the learning compute ratio was 4.40 (bad), against the
0.85 above. The 0.85 compared against separate networks of fixed size.
*Corrected 16 December 2026: the agent made an assumption that does not hold, and more investigation is needed.* The audit of finding P4 (14 December 2026, about 00:28 UTC) found that
in this learner each task has its own answer neurons chosen by the program,
that the cost counts only the inputs and neurons a task is said to use (a
count on paper, never timed), and that this breaks the rule of no outside
hands. The same ledger is used on the separate-network side, so the ratio is
fair in count and unmeasured in seconds.

**What made it work.** Variants of the same network show which parts
matter. Ratio 0.79 for the main arrangement, 0.94 when the four bracket
tasks had answer neurons of their own, 1.66 with two hidden layers, 2.24
with the tasks in random order, and 3.83 with half the hidden neurons (L4).
In the four-task case, teaching B4 first cost 1.42 times the separate
networks and teaching all four together cost 2.32 (K1). The saving is real
reuse and not a general warm-up: B4 took 263 training steps after B1 to
B3 with their true answers, 1,013 after B1 to B3 with shuffled answers,
and 500 from nothing (K1).

**A correction, and a better comparison (M4).** When both sides use only
adding neurons and the shared network is tuned more widely, the ratio is
0.68 on 30 runs (below 1 on all 30) and 0.62 on the coordinator's 20
runs (below 1 on all 20). But if the separate networks may use product
neurons and two layers, they become cheap enough that the ratio is 0.95
(below 1 on 22 of 30 runs) and 1.01 on the coordinator's runs (below 1 on
10 of 20). The claim made on 13 December was: for a given kind of neuron,
sharing saves about a third of the training compute on these tasks. It has
not beaten the best separate networks that can be built.

*Corrected 16 December 2026: the agent was wrong.* Finding N4 repeated the count against fixed-size separate networks of
one hidden layer, with the same tasks, and found the open-weights recipe cost
1.23 to 1.36 times as much (bad), not 0.65 to 0.83. Finding N4 explains the gap from the
earlier 0.83 by the earlier separate networks, which had two hidden layers and
cost 1.4 to 1.9 times the one-layer ones. So "about a third cheaper for a given
kind of neuron" holds only against the two-layer separate networks.

**What a rule for when to share changed (P1, P2; new on 16 December 2026).**
Finding P1 (13 December 2026, about 23:45 UTC, round eleven) put tasks in
groups of neurons. Before a task is taught, the learner runs a join test:
the group answers 32 of the new task's questions once, with no training, and
the task joins the group only if its loss (a measure of how wrong the answers
are; 0.69 means knowing nothing) is below 0.14. A task that joins skips the
warm-up. On the four bracket tasks the learning compute ratio against
separate networks grown from small was 0.85, 0.88 and 0.87 on three sets of
ten random starts (the third the coordinator's), and below 1 on 30 of 30
runs (good, but narrow). The answering compute ratio was 1.02 (level) and the
memory ratio 0.83 (good). On the 16-task ladder the learning compute ratio was
0.95 (below 1 on 8 of 10 runs), or 1.01 against separately tuned separate
networks. On unrelated tasks no task joined a group on 30 of 30 runs, which
is right, and the ratio was 1.01, 1.03 and 1.06 at 4, 8 and 16 tasks. Bracket
tasks 2 and 4 never passed the join test and make up 61% of the bill. Two
cautions of the agent: the shared learner was tuned harder than the separate
networks, which may favour it by a few percent, and a question reaches its
group because the program looks up the task's name in a table.

Finding P2 (13 December 2026, about 23:50 UTC) ran the three core ideas as
one learner with five written rules: choose the open task whose loss falls
fastest, test every task believed right every 25 steps, practise only a task
a test finds wrong, add 4 neurons when the summed loss stalls, and give up on
a task after three additions that did not help. On the 16-task ladder it used
0.71 and 0.77 times the work of two learners whose practice is laid out by
hand (good; the coordinator's five other starts gave 0.68), but 1.07 times the
work of the round-six chooser, so choosing by "loss falling fastest" added
nothing; the saving comes from leaving learned tasks alone. Against separate
networks grown from small its learning compute ratio on the ladder was about
level (0.96 to 1.17), its answering compute ratio 3.34 (bad) and its memory
ratio 2.11 (bad).

Finding P4 rebuilt four main results as one plain PyTorch program in which the
task arrives as an instruction on ordinary input neurons and all tasks share
the answer neurons. All four bracket tasks were kept on 10 of 10 runs, but
teaching cost 8.8 times separate networks by formula and 2.1 times in seconds
(both bad), and answering cost 5.5 times (bad). The program had no rule for
when to share, so this says the saving does not appear by itself.

**What limits it.**

- The saving comes almost entirely from the bracket tasks B2 to B4, which
  are 98% of the bill on both sides (L4). They are nested. The twelve small
  tasks cost too little to matter.
- Answering a question afterwards costs more on the one network: 1.2 to
  1.9 times as many multiplications per bracket question, and 7 to 9 times
  as many per question of a small task (M4). An answering compute ratio above 1
  is bad. The owner ruled on 15 December 2026 that answering more cheaply than
  separate networks is no longer required; section 8 describes what is
  measured instead.
- Every hidden neuron still fires on every question (L4).
- The shared network's settings were tuned on only three runs, so it may
  have a little more to give (L4).

### Result 2. The saving stops when tasks are not nested, and the cost then grows faster than the number of tasks (L6, M6, M7, L5)

**What was done.** The same learner was given families of tasks that share
different amounts, and the ratio was measured as tasks were added. Ten
runs not used for tuning; every task right on every run (L6).

| Tasks that were taught | What they share | 2 tasks | 4 tasks | 8 tasks | 16 tasks |
|---|---|---|---|---|---|
| Nested bracket tasks | Each contains the one before | 0.64 | 0.83 | | |
| Different operations on the same two numbers | Inputs and answer neurons | 2.3 | 4.7 | 13 | 49 |
| Random tables on the same two numbers | Inputs only | | 8.7 | 26 | |
| Four different skills | Nothing by design | | 8.8 | 25 | |

*Corrected 16 December 2026: the agent made an assumption that does not hold, and more investigation is needed.* The row "Random tables on the same two numbers" teaches answers drawn by
chance. Such a table is an arbitrary rule and not a false statement about
the world, but it describes nothing real. The owner's rule of 15 December
2026 (wiki/Formal definitions.md, section 0a) says that skills and tasks
must reflect reality. The owner has not yet said whether arbitrary tables
are allowed; until then the coordinator uses them only as a stress test in
a network that is thrown away. The numbers stand as measured; what is in
doubt is whether such tasks are fair lessons for a learner. The "different operations" rows teach
true arithmetic and are not affected.

The coordinator's rerun on ten other runs gave 0.79 for nested tasks
(below 1 on 10 of 10) and 4.60 for different operations (below 1 on 0 of
10) (L6). The 16-task figure for different operations was 57 in a later
experiment that tried to repair it (M7) and 69 in another that used a
different tuning (M6), so the exact size depends on the learner.

**Why the cost grows.** An old task that was right at one test is wrong at
the next, and has to be taught again. This is called slipping. In the
fourth stage old tasks slipped about 8 times, and in the sixteenth about
100 times. The best recipe found, which mixes a fixed pool of 256 old
questions into every step and grows the network from 8 neurons, cut the
16-task ratio from 57.6 to 13.4. The ratio still rises with the number of
tasks. That recipe did not carry over: on the whole ladder it cost 1.20
where the original recipe cost 0.73 (M7).

*Corrected 16 December 2026: the agent made an assumption that does not hold, and more investigation is needed.* The statement that the cost "grows faster than the number of tasks" is true
of the learner that was run here, with open weights and practice laid out by
hand. Finding P2 (13 December 2026, about 23:50 UTC) ran a learner with its own
rules for practice and growth on 4, 8 and 16 different operations on the same
two numbers and got a learning compute ratio of 0.76, 0.64 and 0.58 (below 1 is
good; the coordinator's repeat gave 0.59 at 16 tasks), and finding P1 gave 1.01,
1.03 and 1.06. What is in doubt is the general claim: the comparison in P2 gave
the shared learner two advantages the separate networks did not have, which the
finding states, so more investigation is needed before either figure is taken
as the answer.

**What does hold the cost level.** Giving each new task fresh neurons and
freezing the old ones kept the ratio at 0.61, 0.68, 0.67 and 0.73 for 2,
4, 8 and 16 different operations, with no practice on old tasks (M6). We
read this as "about even with separate networks, not cheaper": the
method is separate networks stored in one place, and about a third of its
saving came from a short warm-up that the separate networks were not
given (M6). A learner that reads the stored answers of old tasks cost
0.18 on a chain of eight tasks where each builds on the last, and 1.2 to
3 times on unrelated tasks (M6). No simple rule chose between the three
ways of treating a new task: a short trial of each could not tell a chain
from unrelated tasks (M6).

**A separate attempt with silent neurons (L5).** With a hard gate per task,
each task switched off about 96% of a shared network of 256 neurons before
anything was computed. Two tasks of one skill shared 3.9% of their open
neurons, and two tasks of different skills shared 0.6%. But each task kept
about as many neurons (9.2) as its own separate network (7.5), so
multiplications per question stayed at 1.23 times separate networks, and
none of ten runs came in below 1. A network with closed gates behaves like
separate networks stored together.

*Corrected 16 December 2026: the agent made an assumption that does not hold, and more investigation is needed.* The switching-off figure of 96% comes from a table of on-or-off gates
indexed by task number and closed by a program outside the network, and the
saving is counted, not run. The audit of finding P4 (14 December 2026) found
that this breaks the rule of no outside hands, that with a cost on open gates
0 of 10 runs learned every task when the design was rebuilt, and that with no
cost 39% of neurons stayed on, and skipping them took 1.14 times the seconds of
computing everything. Finding P3 (13 December 2026, about 23:53 UTC) did it with
gates computed by neurons from a written instruction: 30 small true-or-false
tasks in three skills, 24 taught, every one of the 24 right, about 8 neurons
open for a task (6% of 128), two tasks of one skill sharing 16% of their open
neurons against 1.7% for tasks of different skills. Answering compute ratio was
1.13 to 1.29 (bad), since a task still needs about as many neurons as it needs
alone (8 against 7), and the six held-back tasks were answered at 0.70, no better
than copying the nearest task (0.75).

**What it means.** The saving in training steps is real for tasks that build
on each other, and it is not yet a saving in compute against the cheapest
separate networks (see Result 1). For tasks that do not build on each other
it has not been shown. That is the main open problem (section 7).

*Corrected 16 December 2026: the agent was wrong.* The 13 December draft said "the one-network milestone is real for tasks
that build on each other". Findings N4 and O1 showed it is real against fixed-size
separate networks only; against the cheapest ones the first figure is 2.0 to
2.64 times, and finding P1 brought it to 0.85 to 0.88 times on the four bracket
tasks only.

### Result 3. A network answers what it was never shown only when the task or the answer is written in a helpful form, or the network has a part built for the job (J6, D6, L3, M5, K5, L2)

**What was done.** Tasks or combinations were held back from training
entirely, and the network was tested on them without further training. In
every case below, the figure is compared with a baseline that needs no
learning: giving the commonest answer, or copying the nearest trained
task.

**Instructions written for the network (J6).** Each of 144 four-input
logic tasks was described by an instruction. With 114 tasks trained and 30
held back, accuracy on the held-back tasks was 0.99 when the instruction
set a gate on each hidden neuron, and 0.995 when it was given as extra
inputs. 81% and 95% of the held-back tasks were answered right on every
question. The coordinator's rerun on five other sets of runs gave 0.977
and 0.989. Mastery fell as less of the skill was trained: 0.48, 0.57,
0.75, 0.89 and 0.99 for 10, 25, 50, 80 and 114 of 144 tasks trained, and
the first of these is chance. An earlier version (D6) reached 83% to 86% on
6 held-back combinations of 32, against 35% for the commonest answer and
62% for copying the nearest trained task.

*What limits it.* A person wrote the instruction. A free learned vector
for each task, fitted from half of a new task's questions, gave 0.71 on
the rest, against 0.68 for a fresh small network. The hand-written
instruction gave 0.96 with no questions at all (J6). A free label for
each task carried nothing over to a new one (D7, D4).

**The form of the answer decides what can be answered (L3).** When the
answer to "how many lines" had one output per count, a count never shown
in training was named exactly 2.2% of the time for the count 6. When the
answer was a single number, it was named exactly 75.7% of the time (four
runs each).

**Combinations never shown (L3, M5).** Pictures of one object with one of
four shapes and one of four colours were used, with some shape-colour
pairs never shown. A plain network named both correctly 0.2% of the time.
When a person removed colour from what the shape output could see, both
were right 88.5% of the time. When the network was instead given a hard
gate on each part of its input and a cost on open gates (the known method of L0 regularisation with
hard-concrete gates, Louizos et al. 2018, here used on input planes), it closed
the colour inputs itself, and both were right 82.8% of the time (range 76 to
87; the coordinator's rerun gave 83.3% and 86.7%). A soft gate (one that
can take any value between 0 and 1) did not work: 1.0%. What the person
still chose was how the picture was divided into planes. What the network
found was which planes to ignore (M5).

**Selecting an item by a pointer (K5, L2).** A softmax group answered
pairings of pointer and item that were never shown at 1.00 on 10 of 10
runs, where adding networks, gated networks and product networks scored
about 0.00. But the circuit was built by hand, with one small circuit
reused at every position. A growth rule chose a softmax group by itself
on 10 of 10 runs when it was scored on held-back pairings, and never
chose it when scored on training loss alone. Reusing the circuit at
every position was handed to it and not found (L2). Without that reuse
the group scored 0.16. This is the part of the project nearest to
attention, and it is not yet found by the network on its own.

**Product neurons also made networks smaller (K5, L2).** The smallest size
at which at least 8 of 10 runs learned the task fell from 8 to 4 neurons on
the calculator task and from 6 to 3 on B1 (one layer). With two layers it
fell from 16 to 8 on B2 and from 16 to 6 on B4. Product neurons did not help
the shared ladder network (M4).

### Result 4. Growing a network from one neuron, with weight decay, answered more held-back sums and comparisons than a large network, but it is not shown to find the rule (M2, L1, O2, P4, P6)

**What was done.** Four kinds of task were used. A third of the questions
of each was held back. The held-back share answered right was measured at
the moment every training question was right. Weight decay is a small pull
of every weight toward zero at each step. Ten runs each.

**Result.** On sums and differences of the digits 0 to 7, a network of 20
hidden neurons answered 0.03 to 0.05 of the held-back questions. A network
grown from one neuron with weight decay, stopped at the first size that fit,
answered 0.35 to 0.46 with 2 to 3 hidden neurons. The coordinator's rerun
on ten other runs gave 0.28 against 0.02, 0.44 with stronger decay and
0.52 when the network waited longer before adding a neuron. On comparisons
(less, equal, greater) the figures were 0.75 to 0.79 for the large network
and 0.90 to 0.94 for one hidden neuron (coordinator: 0.77 and 0.92).

**What does not help.** A network fixed at 3 or 4 hidden neurons from the
start mostly failed to fit at all. Squeezing a network that already has 20
neurons changed nothing, because it is right on its training questions
within tens of steps. On the calculator task (held-back pairings of
operator and number) no size or pressure beat always giving the commonest
answer (0.14 to 0.28 against 0.24). On the pointer task a plain network
scored 0.00 to 0.04 at every size. Training on long after the fit raised
held-back sums only from 0.04 to 0.14 over 40,000 steps, at about 700
times the work (M2).

**Why we believe it.** It was seen on forty runs over four sets of runs,
always in the same direction, though the size of the gain ranged from 0.28
to 0.52. A related result (L1) found the same thing in another setting: a
network with 20 hidden neurons memorised every training sentence in about
70 steps and answered held-back sums at 0.04, while the commonest answer
alone scores 0.05, and a network squeezed to 4 hidden neurons with weight
decay reached 0.42.

**What it means.** On sums and comparisons the network with the least work
answered more held-back questions than the large one, where a small rule
exists and the network has the parts to express it. That argues for building
networks up from nothing. It does not help where the parts are missing.

*Corrected 16 December 2026: the agent made an assumption that does not hold, and more investigation is needed.* The draft title said the grown network "finds rules". The held-back score
of 0.35 to 0.46 on sums equals the score of the shortcut "a + b is the same as
b + a" (0.38 to 0.46), so it does not show that the network learned arithmetic.
The effect of weight decay and a small network is the known grokking result at
small scale. In the one plain program of finding P4, with each number given as
one value, a network grown to 3 neurons answered 93% of unseen sums, but a
fixed network of 64 neurons also answered 90%; with each digit on its own input
both answered 0%. So "a large network only memorises" was not seen in that
program. The agent's best figure in finding P6 (0.71 with 2 neurons) was the best
of five settings tried on the same six random starts, and the coordinator's
repeat gave 0.67.

New since 13 December 2026. Finding O2 (13 December, about 22:55 UTC) showed that
"add a neuron when learning stalls, then remove what is not needed" reached the
proven smallest network on 360 of 360 runs, on tiny true-or-false tasks that need
at most one hidden neuron. Grow-then-prune is published (NeST, cascade-correlation
with pruning); what we have is the check against a proven smallest network. Finding
P6 (14 December, about 01:20 UTC) ran the policy on tasks that need several hidden
neurons. With product neurons it ended at the smallest known network on 10 of 10
runs on the calculator task (4 neurons), bracket task 1 (3) and bracket task 2
(8, two layers). With adding neurons only it learned the calculator on 6 of 10
runs and bracket task 2 on 0 of 10. On unseen questions it learned the rule in
part for sums (0.71, as above) and for comparisons (0.88 to 0.90; always giving
the commonest answer scores 0.36), but on the calculator and both bracket tasks
every network only memorised (0.00 to 0.30 against 0.19 to 0.33 for the commonest
answer).

### Result 5. New senses join the number skills through a shared code, with no labelled examples for the new skill (J9, K6, M3)

**What was done.** Readers of pictures and of sound were trained, and then
placed in front of part of a network that already knows "less", "equal"
and "add" on numbers. The reader's output is a number, so it can feed those
tasks. Pictures are drawn by code and the sounds are pure tones, so every
result here is on synthetic input.

**Seeing.** A reader that first finds the board's corner and cell size
read 98.7% of whole Connect Four boards from 100 training pictures. The
unchanged champion playing through it scored 0.685 against 0.705 from
symbols (J9). Pictures of 1 to 7 lines were counted exactly 44%, 63%, 82%
and 92% of the time from 100, 300, 1,000 and 3,000 training pictures,
where guessing scores 15% (K6). Placed in front of the "less" task, the
reader answered "which picture has more lines" 93.5% of the time on 2,000
unseen pairs with no labelled pairs. Always answering "no" scores about
70%. Learning the same task from labelled pairs alone gave 76.8% with 100
pairs and 90.4% with 1,000 (K6). A digit reader placed in front of
"equal" and "less" gave 98.4% with no labelled pairs, against 69% to 80%
from labelled pairs alone (J9).

**Hearing.** Counting 1 to 7 beeps was 99.4% exact from 300 clips, and a
count of 6 never shown was named exactly 99.9% of the time when the answer
was one number (2.0% with one output per count). "Which clip is faster"
reached 97.9% with no labelled pairs, against 83.9% from 200 labelled
pairs and 97.3% from 2,000 (M3).

**Easier tasks first.** For seeing, three separate attempts found no
gain (I3, J9, K6). For hearing it helped for the
first time: counting reached 85% in 200 steps after five easier rungs,
against 550 from nothing and 500 after rungs with shuffled answers. But
teaching the rungs took 800 steps to save about 350, so it paid only on
that one task (M3).

**Limits.** The shared meaning across senses is weak. In one test, the
hidden activity for a number picked out the same number in another channel
49% of the time (chance 14%, separate networks 11%; K6). In hearing it was
36 to 39% against 30 to 31% for separate networks, inside the spread
between runs (M3). The board reader fails with heavy noise (47% of boards
after training on noise and lighting, up from 13.5%, K6) and when the
cells are small. The champion playing through the reader with the board
anywhere in the picture scored 0.49 (J9).

### Result 6. Reading one symbol at a time works on a small language of arithmetic, but a network with room memorises, and what it learns does not reach longer sentences (L1, M1, K2)

**What was done.** A language of 235 sentences on the digits 0 to 7 was
built, in five kinds: `a < b`, `a + b`, `a - b`, `next a` and `max a b`.
The task is to give the last symbol. A third of each kind was held back.
Each symbol has a learned vector of four numbers (L1). In a second step the
symbols arrived one at a time, as they do to a language model, which
needs memory of the earlier ones (M1).

**What it cost (M1).** A window holding the inputs of the last 4 symbols
learned every sentence on 10 of 10 runs at 1.14 times the compute of
fixed positions (the coordinator's rerun: 1.00). Memory kept inside hidden
neurons learned them at 5.4 and 6.5 times. A window of 3 symbols and no
memory learned them on 0 of 10 runs.

**What was learned.** Held-back sums were answered at 0.03 with room to
spare, and at 0.28 to 0.49 with the hidden layer squeezed to 4 neurons (M1).
Longer sentences, such as `a + b + c = d` after two-term sums, were not
answered at all. Finding N1 (13 December 2026, about 20:31 UTC) added attention over
the recent symbols, which did not fix this, though given a few examples of longer
sums the network picked them up about three times better than one without
attention. One real case of carry-over between kinds was found:
learning "add" first made held-back "subtract" sentences 0.38 right
against 0.08 from nothing and 0.07 after "add" with shuffled answers (L1).
The same did not hold from "less" to "add" (L1).

**Meaning in the vectors (K2, L1).** The learned vectors of the digit
symbols lined up in order of value where the task needs order: rank
correlation 0.97 for "less" and 0.81 for "add", against 0.12 for "one
more" and -0.05 for "equal" (K2). Nobody designed that. Symbols alone
could not answer sums never trained on (0.08 to 0.15), but symbols fitted
onto a network that already knew numbers answered 0.47 of them (the
coordinator's runs: 0.54), against 0.07 for a shuffled control (K2).

**Limits.** One network for the five kinds cost 5.3 to 9.9 times five
separate networks (L1). The reading step was done in code outside the
shared network because the shared code was too slow at these sizes (M1).
All of it is tiny.

## 5. Smaller results

| Result | Number | Finding |
|---|---|---|
| Connect Four: the best policy reads the board once and scores 0.705 on the 14 standard openings, but 0.600 on 120 it was never selected on. A person played it three times and lost all three games | | G1 |
| Two networks trained from random weights match the champion on the fair test | 0.610 and 0.609, against 0.600, after about 9.5 to 9.8 hours | G3 |
| The champion fires sparsely: about 12.6% of its 8,320 units on a position. A network of 81,885 weights plays as strongly as one of 764,872 | | J3 |
| ReLU neurons with a gate and a cost on activity make each task fire about 8% of a shared network | 99% for tanh, 48% for ReLU alone | K4 |
| A learner that picks its own next task by learning progress beats a fixed easy-to-hard order, mostly by not training tasks already learned | 3.06 against 4.21 (thousand million operations, median) | K3 |
| Going back only to a task that has slipped matches practising everything, at about a fifth of the work | 0.950 for 178,000 against 896,000 | E1 |
| Cross-entropy loss fixed the "one question wrong" failure of squared error | 120 of 120 runs learned, against 55.8% of runs with squared error | C1 |
| A growth rule that adds a neuron when learning stalls learns tiny true-or-false tasks that gradient descent alone cannot | "Same" on 10 of 10 runs against 0 of 10 | C2 |
| The Connect Four champion plays as well from a picture of the board as from symbols, once a reader has been trained on about 300 pictures | 0.705 either way | I1 |

Notes on rows of this table, written on 16 December 2026.

- Row "ReLU neurons with a gate and a cost on activity" (K4). *Corrected 16 December 2026: the agent made an assumption that does not hold, and more investigation is needed.* "Each task fires
  about 8% of a shared network" is a count on paper. Finding P4 found that silent
  neurons were still multiplied in the code, and that skipping them was not faster.
- Row "The champion fires sparsely" (J3). *Corrected 16 December 2026: the agent made an assumption that does not hold, and more investigation is needed.* The 12.6% is a count of silent
  neurons on paper; the saving has not been timed.
- Row "A growth rule that adds a neuron when learning stalls" (C2). *Corrected 16 December 2026: the agent made an assumption that does not hold, and more investigation is needed.* The
  result is on tiny true-or-false tasks only ("Same" on 10 of 10 runs against 0 of 10).
  Finding P6 shows the policy fails with adding neurons on bracket task 2 (0 of 10
  runs), and grow-then-prune is a published idea.
- Row "A learner that picks its own next task" (K3). The row says the saving comes
  mostly from not training tasks already learned. That is the part we may claim; picking
  the next task by learning progress is published (Matiisen et al. 2017, Teacher-Student
  Curriculum Learning), and finding P2 found that choosing by "loss falling fastest"
  added nothing over the round-six chooser.
- Row "Going back only to a task that has slipped" (E1). This is rehearsal triggered by
  measured forgetting. What we add is that the tests are charged.

## 6. What did not work

| The idea | What we expected | What happened | Finding |
|---|---|---|---|
| Freeze the neurons old tasks use, and let new tasks read them | The network would find the smallest shared size | Never reached 3 neurons on four tasks that fit in 3 (0 of 20 runs). Frozen networks of fixed size ran out of room | A2, A4, A5 |
| Teach 16 tasks to one network so that it costs less than separate networks (early version) | A saving | 5.6 to 6.5 times the work | finding B4, J7 |
| A stored vector at each neuron saying what it is for, used to wire, protect or switch neurons | Fewer neurons or better protection | No fewer neurons; protection kept up to 30 of 32 tasks against 32 for freezing; recomputing the vector was as good | C9, J2 |
| The same vector used as a key to a gate for held-back tasks | Better mastery | No better than a plain gate, at 1.4 to 1.7 times the stored numbers | J6 |
| A learned description of each task, to pick up a new task from half its questions | Faster learning of new tasks | 66% against 80% for a fresh network; 0.71 against 0.68 later | D4, J6 |
| A gate on a whole neuron, for tasks that seem to need multiplication | Smaller, cheaper bracket tasks | No saving; the network did not choose the operators as gates | J5 |
| Easier seeing tasks first | Cheaper board reading and counting | up to 45.7% of boards right against 52.1% from nothing; 63.3% against 63.6% for counting | I3, J9, K6 |
| A small game first, then Connect Four | A saving | Early head start that faded, and it was not a saving once the small game's games were counted | finding B8, J8 |
| Mixed lessons to hold the small game | Connect Four unharmed | The small game was held at 0.972 to 0.977, but Connect Four fell behind on all three runs | J8 |
| Growth rule that adds a neuron when stalled, in tic-tac-toe | Better than a fixed size | 0.90 to 0.94 against 0.98 to 0.99 | C3 |
| Blind search for learning rules | A better rule than ours | Tied it: 81% against 82% on unseen three-input tasks | F2 |
| A learner that picks tasks by learning progress would find the right order | The hand-written order | The order learned was no closer to it than a random choice was (0.78 and 0.79) | K3 |
| Sparse firing alone would put one network below separate networks | Lower compute | 1.76 and 1.12 times on the three-skill and random task sets, and 1.23 with gates | K4, L5 |
| Regions of the network that follow skills would arise by themselves | Overlap higher within a skill | 27% against 20% (tiny gap); with hard gates, 3.9% against 0.6%, still small in absolute terms | K4, L5 |
| Open weights for many unrelated tasks | Cheap, as for nested tasks | 49 to 69 times separate networks at 16 tasks, rising with every task | L6, M6, M7 |
| Product neurons in the shared ladder network | A clear saving | None; 1.5 times more with half product neurons in one layer | L4, M4 |
| Squeezing a network that already has room | Rules found | Nothing changed | M2 |
| A soft gate to close inputs | The same as a hard gate | 1.0% against 82.8% | M5 |
| Symbols learned alone answer sums never trained on | Some generalisation | 0.08 to 0.15, which is chance | K2 |
| Memory in hidden neurons for the symbol stream | A cheap form of memory | 5.4 to 6.5 times the compute of the window | M1 |
| Randomising Connect Four moves for the whole game | More varied games, faster learning | No better; four runs of one design ranged 0.077 to 0.219. The same sweeps twice returned "cannot tell", so they are paused | K7, L7 |
| One output per count, or per shape-colour pair | Unseen counts and pairs named | 2.2% for a count never shown; 0.0% for pairs never shown | L3 |
| A board reader trained on one view | It would survive a shift of half a cell | It broke at a shift of 3 pixels. Fixed by a first step that finds the board | I2, J9 |
| Three in a row carries over to four in a row | A network taught two and three in a row would reach 0.90 exact score on four in a row before playing it | 0.77 to 0.84 in five designs, where random play scores 0.769 (bad); no design needed fewer games than starting from nothing. Four in a row did help three in a row (0.856 against 0.68) | O3, P7 |
| Kinds of neuron beyond four, a charge for each kind, and bundles of two neurons | Fewer kinds and reusable bundles | Four kinds (adding, product, softmax group, maximum) cover eight of nine tasks; the charge changed nothing and no bundle helped | P5 |
| A small grown network learns the rule on the calculator and the bracket tasks | Held-back share well above the commonest answer | 0.00 to 0.30 against 0.19 to 0.33 for the commonest answer: it memorised | P6 |
| The main sharing results rebuilt as one plain program | They carry over | Tasks were kept, but teaching cost 2.1 times (seconds) and answering 5.5 times separate networks, and 32 unrelated tasks were kept on 7 of 10 runs | P4 |

Notes on rows of this table, written on 16 December 2026.

- Row "Open weights for many unrelated tasks". *Corrected 16 December 2026: the agent made an assumption that does not hold, and more investigation is needed.* The 49 to 69 times is for the
  learner with open weights and practice laid out by hand. A learner with its own rules for
  practice and growth cost 0.58 at 16 tasks (P2), against separate networks that were given
  fewer of its advantages; see the correction in Result 2.
- Row "Regions of the network that follow skills would arise by themselves". *Corrected 16 December 2026: the agent made an assumption that does not hold, and more investigation is needed.*
  The 27% against 20% and the 3.9% against 0.6% (L5) come from gates set by a table outside the
  network. Finding P3, with gates computed by neurons, found that parts do form: tasks of one
  skill shared 16% of their open neurons and tasks of different skills 1.7%. Whether this
  amounts to an emergent mixture of experts is not shown: each task still kept about as many
  neurons as it needs alone (8 against 7), so Csordas et al. (2021), who report that ordinary
  networks fail to reuse submodules, is not contradicted.

## 7. Open problems, in order of importance

1. **Choosing, per task, between reusing old neurons and taking fresh,
   protected ones.** Reusing is far cheaper in training steps for nested
   tasks and costly for unrelated ones, and fresh neurons cost about as much
   as separate networks for unrelated tasks. The 13 December draft said that
   a short trial could not tell the two kinds apart, and that whether a hard
   gate that costs something to keep open can make the choice was untested
   (L6, M6, M7). *Corrected 16 December 2026: the agent was wrong.* Finding N2 (round nine) had already tested gates that
   cost something to leave on, and no single cost worked for both nested and
   unrelated tasks. Findings O1 and P1 found a test that does tell them apart:
   one pass over 32 questions with no training. On unrelated tasks no task
   joined a group on 30 of 30 runs, and on nested bracket tasks task 3 did.
   What remains open: in P1 the program looks up a task's name in a table to
   find its group, which the owner's rule of no outside hands does not allow,
   and bracket tasks 2 and 4 never join.
2. **Beating the best separate networks, not only matching them.** The 13
   December draft said the one-network ratio was about 0.65 against separate
   networks of the same kind of neuron and about 1 against separate networks
   of product neurons. *Corrected 16 December 2026: the agent was wrong.* Against separate networks grown from small with a
   warm-up, the cheapest we know, the single network cost 2.0 to 2.64 times as
   much (N4, O1) and, with a rule for when to share, 0.85 to 0.88 times on the
   four bracket tasks (P1; below 1 is good). The figure for the 16-task ladder
   is 0.95 to 1.01 (P1). The open step is a shared network that is clearly
   cheaper to teach and not only level, on more than four tasks, with every
   figure timed on running code (P4) and the shared learner and the separate
   networks tuned equally hard.
3. **A network that finds the structure of a task for itself.** The best
   mastery results used an instruction, a code or a separation chosen by a
   person. The network failed in three rounds to learn an instruction for
   itself (J6, D4, D7). The hard gate found one separation (M5), and
   nobody yet knows whether it would find colour where colour does not
   come on its own planes.
4. **Answering what was never seen without being handed the right part.**
   The softmax group generalised, but its reuse at every position was
   given, not found (L2). Longer sentences than those trained are not
   answered, even with attention over the recent symbols (M1, N1).
5. **Sparse firing that also saves work.** The 13 December draft said hard
   gates can close 96% of a network, and it still costs 1.2 times separate
   networks, because each task keeps its own neurons. *Corrected 16 December 2026: the agent made an assumption that does not hold, and more investigation is needed.* The 96% came from a
   table of gates set outside the network (finding L5, audited in P4). With
   gates computed by neurons (P3) a task opens 6% of the neurons and answering
   costs 1.13 to 1.29 times separate networks, and 1.9 times in seconds on one
   core in the agent's measurement (1.3 in the coordinator's), because a task
   still needs about as many neurons as it needs alone. Savings need one
   neuron's work to serve several tasks.
6. **Scale and noise.** Every network here is tiny except the Connect
   Four policy. The board reader fails with noise and lighting (K6, J9).
   Connect Four designs cannot be told apart at 3,000 games with four runs
   (K7, L7).
7. **Thin evidence, and the world model.** Many results rest on three to ten
   runs and one agent's code (H3). The 13 December draft said the world model,
   which the project owner asked for, and a test of whether a softmax group
   over recent symbols helps longer sentences, "are being run now and have no
   finding yet". *Corrected 16 December 2026: the agent made an assumption that does not hold, and more investigation is needed.* This is out of date and was not shown wrong: findings N1
   and N5 (both 13 December 2026, about 20:31 and 21:08 UTC) now exist. I could
   not tell which of the two forms fits and used the second for this reason:
   N5's headline, that a learner planning inside a learned model of a tiny
   physical world needs about 20 times fewer attempts than trial and error, is
   a comparison with a table-based learner in a 16-position world, where
   published model-based reinforcement learning already shows such gains, so
   more investigation is needed. The world-model score the owner asked for is
   defined in `wiki/Formal definitions.md`, section 2a, and has not yet been
   measured for any result in this report.

## 8. New since 13 December 2026 (written on 16 December 2026)

### 8.1 The owner's rulings of 15 December 2026

These are instructions from the project owner; the source is `swarm/ROUND12.md`.

1. **Tasks must be true.** "Skills and tasks must reflect reality. Please do not
   teach learners wrong math, wrong physics or anything that is factually wrong."
   A control with made-up answers is allowed only in a network thrown away after
   the comparison, and must be labelled as a control (`wiki/Formal definitions.md`,
   section 0a).
2. **Few exposures.** An **exposure** is one showing of one question, with its
   right answer, during learning. "A baby probably learns tasks like these by
   being shown a task tens of times." Every experiment now reports the exposures
   to learn beside compute. Learned alone, the 15 easiest of 100 tasks need 10 to
   30 showings of each question, the middle task 295, and the calculator and
   bracket tasks 500 to 1,450 (`growing_networks/work/taskbank/measure_results.json`).
   Tens is the aim; most tasks are far from it.
3. **Learning must be durable and must help later learning.** Six qualities are
   defined in section 2a of `wiki/Formal definitions.md`: held-back accuracy,
   durability, relearning saving, forward help, head start and breadth. This
   report so far measured only held-back accuracy (the share of unseen questions
   answered right) and, for forward help, the number of training steps.
4. **The two-arm test.** In arm A the complex task is taught from nothing; in
   arm B a simpler related task is taught first. The test asks whether arm B needs
   fewer exposures and whether the learning lasts better. Three in a row helping
   four in a row is not given up on (finding P7 below).
5. **The owner's hypothesis**: learning that builds a model of the world is the
   learning that helps with later tasks. The world-model score is defined in
   section 2a; no result here has measured it yet.
6. **The cost to answer.** Answering more cheaply than separate networks is no
   longer required: "bespoke networks will be smaller and cheaper to operate, but
   they by definition will only work on a single skill". What is measured is the
   **expected cost to answer**, the compute per question averaged over how often
   each task is asked, and how it grows with the number of skills. The owner's guess
   is that it grows like the logarithm of the number of skills. Nothing in this
   report measures it yet; the answering compute ratios above are not the same
   thing and are no longer called failures when they are above 1.
7. **The network chooses its own output**, and the program may say when a task
   begins and ends, for now. Kinds of neuron beyond the ordinary adding neuron
   are parked, not dropped. Connect Four is "mastered" when the network, with no
   thinking ahead, beats a player that thinks perfectly 6 or 8 moves ahead.
8. **One set of terms across documents.** This report was changed on 16 December
   2026 to use the terms of `wiki/Glossary.md`: "neuron" for "node", "learning
   compute ratio" for "the one-network ratio".

### 8.2 New findings

- **Reuse check and no warm-up for a joined task (P1).** 13 December 2026, about
  23:45 UTC. Learning compute ratio 0.85 to 0.88 on four nested bracket tasks, below 1
  on 30 of 30 runs; see Result 1.
- **The three core ideas in one learner (P2).** 13 December 2026, about 23:50 UTC; see
  Result 1. A learner that chooses its next task, tests what it believes it knows,
  practises only what slipped, adds neurons when stuck and gives up on a task that
  does not improve ran the 16-task ladder with every task right on 10 of 10 runs.
- **Switches computed by neurons (P3).** 13 December 2026, about 23:53 UTC; see Result 2.
- **Audit against the rule of no outside hands (P4).** 14 December 2026, about 00:28 UTC.
  Of 85 findings, 37 meet part 1 of the rule (the network answers by itself), 20 break
  it, 25 meet it only if a bare task number counts as an instruction, and 3 could not be
  judged. This was read from the findings and the opening of their code, not every line.
- **Four kinds of neuron (P5).** 14 December 2026, about 01:00 UTC. The ordinary adding
  neuron, the product neuron, a softmax group and a maximum neuron give a network within
  a quarter of the smallest known on eight of nine tasks. A growth rule choosing among
  kinds did little better than adding neurons alone.
- **Grow-then-remove on larger tasks (P6).** 14 December 2026, about 01:20 UTC; see Result 4.
- **Three in a row to four in a row (P7).** 14 December 2026, about 01:20 UTC. A network
  taught two and three in a row scored 0.77 to 0.84 on four in a row before playing it,
  where random play scores 0.769 (bad); five designs, six runs each, and a coordinator
  repeat agreed. A longer line helped the shorter: a network taught two and four in a row
  scored 0.856 on three in a row against 0.68 from nothing, and reached 0.90 in 320 games
  against 1,920 to 3,200.
- **Transfer between games (O3).** 13 December 2026, about 23:10 UTC. A network that
  learned three in a row on one small board scored 0.92 to 0.97 on a bigger board before
  playing it (the score is the share of positions where its move keeps the best result
  perfect play allows; 1.0 is perfect), and reached 0.95 in 320 to 640 games against about
  5,920 from nothing. A control with random winners gained nothing. The gain does not last:
  after 20,000 games the carried networks stood at 0.987 against 0.980. Counting the first
  game, there is no saving if only the second game is wanted. Between games with a different
  winning rule nothing carried over (see P7). Six runs for each arm.
- **A larger task bank.** `wiki/The task bank.md`: 130 tasks in 24 skills (61 tasks in 12
  skills before round eleven). For 69 of the 101 tasks whose questions are written out in
  code, the code checks on every question that the task builds on another. Until now almost
  every sharing result rested on three bracket tasks.

### 8.3 What the rulings change in this report

The results above were measured with the earlier requirements. They report
accuracy and compute but not exposures to learn, durability, relearning saving, forward
help of the kind defined on 15 December, or the expected cost to answer. None of them has
been taught a deliberately false answer except the controls named in Result 2 (random
tables) and the coin-flip task of finding P2, which the rule of 15 December now allows
only as a labelled control. I did not check whether the 32 unrelated true-or-false tasks of
finding J4 have random answers.

## 9. What is already published, and what we may claim

This section applies the 14 points of `swarm/agents/sources/note.md`, written on 13
December 2026 by the agent `sources` after reading the literature (138 papers opened, some
only at abstract level). The note's list of what a person with publisher access should
open comes first: Durbin and Rumelhart (1989) and Jayakumar et al. (2020).

**Already known, under other names.**

1. Neurons that multiply are known as product units, sigma-pi units, quadratic neurons,
   gated linear units and attention. We say "multiplicative (quadratic) neurons, a known
   extension". The original of 1989 (Durbin and Rumelhart) was not opened.
2. A learner that picks its next task by learning progress was published in 2017
   (Matiisen et al., Teacher-Student Curriculum Learning), which also revisits tasks that
   get worse and was tried on addition. Our K3 says most of the saving comes from skipping
   tasks already learned; that is what we say.
3. Practising only a task that has slipped is rehearsal triggered by measured forgetting.
   The honest new point is that we charge for the tests.
4. Growing a network and then pruning it is published (NeST, cascade-correlation with
   pruning). We say "on tiny true-or-false tasks" every time, and do not call it a new policy.
5. The quick reuse test (O1, M6) is the same kind of test as LEEP (Nguyen et al., 2020),
   which scores transfer from one untrained pass of a new task through an old model. Ours
   is used as a switch between joining a group and starting fresh.
6. The hard gate that learns which inputs to ignore (M5) is L0 regularisation with
   hard-concrete gates (Louizos et al., 2018), used on input planes.
7. The comparison in N5 is with a table-based learner in a 16-position world;
   published model-based reinforcement learning already shows this kind of gain, at a large
   cost in computation. The part to check against the literature is that outputs given as
   numbers answered about 70% of unseen situations against 8% for one output per value.
8. M2: see Result 4. The weight-decay and small-network effect is the known grokking result
   at small scale.
9. The words "one network is cheaper than separate networks" always carry the qualifier
   "only for nested tasks, and only against separate networks that were not grown from
   small", and the corrections 0.71, 0.85, then 2.0 to 2.64 stand in the same paragraph. The
   field compares accuracy and memory; our accounting of compute ratios may be new.
10. L5 does not show an emergent mixture of experts: each task kept its full neuron count.
    Large language models show emergent sparsity and modules; ours does not yet. Ordinary
    networks are reported to fail to reuse submodules (Csordas et al., 2021).
11. O3 is fine as stated, with six runs per arm. Transfer between board sizes and game
    variants is already known (Soemers et al., 2021). Our specific point is that it vanished
    when the winning rule changed (P7).
12. K2 is a small-scale confirmation. Larger models are reported to use circular, digit-wise
    or Fourier structure for numbers and not a straight line of value, so "numbers become a
    number line" is not claimed.
13. Names to use in anything shared: continual learning (for "one network taught in turn"),
    rehearsal (for "lessons"), forgetting (for "slipped"), parameter isolation (for "fresh
    and protected"), zero-shot task generalisation, compositional generalisation, activation
    sparsity and conditional computation.
14. Several 2026 papers (for example Song and Ye, Manir and Rupa) were read at abstract
    level only.

**Possibly new, at small scale only** (`docs/20261214-recap.md`, section 6): counting the
compute of one shared network against separate networks grown from small, with tests and
practice included; a quick test used as the switch between "share" and "start fresh";
grow-then-remove checked against a proven smallest network on tiny true-or-false tasks; and
game transfer vanishing when the winning rule changes.
