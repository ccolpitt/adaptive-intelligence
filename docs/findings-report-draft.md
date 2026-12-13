# 20261213 What we have found so far: a draft report

*Note added by the coordinator after this draft was written: finding N4 (round nine) changes result 1. Against separate networks that are grown from small with a warm-up, which are about half the cost of the fixed-size ones used below, the shared network costs 2.0 to 2.55 times as much on the bracket tasks. The saving in training steps still holds. Result 1 needs rewriting with that in it.*

*Draft for the project owner to edit. Written on 13 December 2026 from
`wiki/Findings.md`. Every claim carries a finding number such as K1 or
M4, so a reader can look up the evidence in that file. The experiments were run on 12 and 13 December 2026. Finding numbers that begin with B (B1 to B8) are not the bracket tasks B1 to B4; where the two could be confused, the text says "finding" or "bracket task".*

---

## 1. The aim

The project owner's aim is an intelligence that does not need a large
language model, that learns each new skill faster than the one before, and
that is efficient.

We work toward it in small steps that can be measured exactly. This report
describes what has been measured so far. It reports results that went
against our expectations as plainly as the ones that went with them.

The short version of where things stand:

- One small network can be taught many tasks one after another, keep every
  one of them, and cost less compute than a separate network for each task.
  This holds only when each task contains the one before it, and the margin
  is about a third at best (section 4, results 1 and 2).
- A network can answer tasks and questions it was never shown, but only
  when a person has written the task or the answer in a suitable form, or
  has given the network a part built for the job (result 3).
- Several earlier hopes failed. The table in section 6 lists them.

## 2. Words used in this report

The report assumes you know what a neural network is. These are the terms
this project uses, with the meaning they have here.

- **Node.** One artificial neuron. A **hidden node** is a node between the
  inputs and the answer; "the network has 64 nodes" means 64 hidden nodes.
  The number of hidden nodes is our measure of a network's size.
- **Weight.** The number on a connection between two nodes. Training
  mostly means changing weights.
- **Activation function.** The curve a node applies to its summed input.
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
  zero) costs nothing. Unless a sentence says otherwise, the ratios in this
  report compare compute only.
- **The one-network ratio.** The compute of teaching N tasks one after
  another to a single network, divided by the compute of teaching each task
  to its own network. Both sides count everything: training, practice on
  old tasks, tests, and failed attempts. A ratio below 1 means the single
  network was cheaper. Every task must be right on every question for a
  run to count.
- **Open weights, frozen weights.** With open weights, learning a new task
  may change anything in the network. With frozen weights, the connections
  into nodes that old tasks rely on are fixed.
- **Mixed lessons.** While a new task is being learned, each step also
  trains the few old tasks that are currently doing worst.
- **Nested tasks.** Tasks in which each contains the one before it. The
  four bracket tasks B1 to B4 are the main example: expressions with
  brackets, where B1 has 27 questions, B2 has 243 and B3 has 486.
- **The task ladder.** Sixteen tasks, easiest first: copy, not, and, or,
  same, different, a three-term expression, equal, less, one more, add, a
  calculator task, and the four bracket tasks.
- **Gate.** A connection that multiplies a node's output instead of adding
  to it. A **hard gate** is exactly 0 or 1 (or -1, 0, +1). A **product
  node** outputs the product of two weighted sums of its inputs. A
  **softmax group** is an activation function applied to a group of nodes
  so that their outputs add up to one.
- **Separate networks.** The comparison side of the ratio: one network per
  task, each with the size and learning rate that make it cheapest.

## 3. How the work is done

**Small networks and exact tasks.** Most experiments use networks of a
few nodes to about 128 hidden nodes, and tasks whose questions can all be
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
  networks that were allowed product nodes. They became as cheap as the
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

## 4. The results that matter most

### Result 1. One network can learn tasks one after another for less compute than separate networks, when each task contains the one before (K1, L4, M4)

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

**The whole ladder of 16 tasks (L4).** One network with 64 hidden nodes,
taught the 16 tasks in order, cost about 0.85 of 16 separate networks:
below 1 on 33 of 40 runs, with the coordinator's 20 runs giving a median
of 0.86 (range 0.58 to 1.21, below 1 on 16 of 20). It stored 5,086
weights against 14,372 (0.35 times). Every task was right on every
question in all 40 runs. The ratio on this ladder fell as the learner
improved: 5.7, then 2.2, then 1.03, then 0.85.

**What made it work.** Variants of the same network show which parts
matter. Ratio 0.79 for the main arrangement, 0.94 when the four bracket
tasks had answer nodes of their own, 1.66 with two hidden layers, 2.24
with the tasks in random order, and 3.83 with half the hidden nodes (L4).
In the four-task case, teaching B4 first cost 1.42 times the separate
networks and teaching all four together cost 2.32 (K1). The saving is real
reuse and not a general warm-up: B4 took 263 training steps after B1 to
B3 with their true answers, 1,013 after B1 to B3 with shuffled answers,
and 500 from nothing (K1).

**A correction, and a better comparison (M4).** When both sides use only
adding nodes and the shared network is tuned more widely, the ratio is
0.68 on 30 runs (below 1 on all 30) and 0.62 on the coordinator's 20
runs (below 1 on all 20). But if the separate networks may use product
nodes and two layers, they become cheap enough that the ratio is 0.95
(below 1 on 22 of 30 runs) and 1.01 on the coordinator's runs (below 1 on
10 of 20). So the careful claim is: for a given kind of node, sharing
saves about a third of the training compute on these tasks. It has not yet
beaten the best separate networks that can be built.

**What limits it.**

- The saving comes almost entirely from the bracket tasks B2 to B4, which
  are 98% of the bill on both sides (L4). They are nested. The twelve small
  tasks cost too little to matter.
- Answering a question afterwards costs more on the one network: 1.2 to
  1.9 times as many multiplications per bracket question, and 7 to 9 times
  as many per question of a small task (M4).
- Every hidden node still fires on every question (L4).
- The shared network's settings were tuned on only three runs, so it may
  have a little more to give (L4).

### Result 2. The saving stops when tasks are not nested, and the cost then grows faster than the number of tasks (L6, M6, M7, L5)

**What was done.** The same learner was given families of tasks that share
different amounts, and the ratio was measured as tasks were added. Ten
runs not used for tuning; every task right on every run (L6).

| Tasks that were taught | What they share | 2 tasks | 4 tasks | 8 tasks | 16 tasks |
|---|---|---|---|---|---|
| Nested bracket tasks | Each contains the one before | 0.64 | 0.83 | | |
| Different operations on the same two numbers | Inputs and answer nodes | 2.3 | 4.7 | 13 | 49 |
| Random tables on the same two numbers | Inputs only | | 8.7 | 26 | |
| Four different skills | Nothing by design | | 8.8 | 25 | |

The coordinator's rerun on ten other runs gave 0.79 for nested tasks
(below 1 on 10 of 10) and 4.60 for different operations (below 1 on 0 of
10) (L6). The 16-task figure for different operations was 57 in a later
experiment that tried to repair it (M7) and 69 in another that used a
different tuning (M6), so the exact size depends on the learner.

**Why the cost grows.** An old task that was right at one test is wrong at
the next, and has to be taught again. This is called slipping. In the
fourth stage old tasks slipped about 8 times, and in the sixteenth about
100 times. The best recipe found, which mixes a fixed pool of 256 old
questions into every step and grows the network from 8 nodes, cut the
16-task ratio from 57.6 to 13.4. The ratio still rises with the number of
tasks. That recipe did not carry over: on the whole ladder it cost 1.20
where the original recipe cost 0.73 (M7).

**What does hold the cost level.** Giving each new task fresh nodes and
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

**A separate attempt with silent nodes (L5).** With a hard gate per task,
each task switched off about 96% of a shared network of 256 nodes before
anything was computed. Two tasks of one skill shared 3.9% of their open
nodes, and two tasks of different skills shared 0.6%. But each task kept
about as many nodes (9.2) as its own separate network (7.5), so
multiplications per question stayed at 1.23 times separate networks, and
none of ten runs came in below 1. A network with closed gates behaves like
separate networks stored together.

**What it means.** The one-network milestone is real for tasks that build
on each other, and it has not been shown for tasks that do not. That is
the main open problem (section 7).

### Result 3. A network answers what it was never shown only when the task or the answer is written in a helpful form, or the network has a part built for the job (J6, D6, L3, M5, K5, L2)

**What was done.** Tasks or combinations were held back from training
entirely, and the network was tested on them without further training. In
every case below, the figure is compared with a baseline that needs no
learning: giving the commonest answer, or copying the nearest trained
task.

**Instructions written for the network (J6).** Each of 144 four-input
logic tasks was described by an instruction. With 114 tasks trained and 30
held back, accuracy on the held-back tasks was 0.99 when the instruction
set a gate on each hidden node, and 0.995 when it was given as extra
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
gate on each part of its input and a cost on open gates, it closed the
colour inputs itself, and both were right 82.8% of the time (range 76 to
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

**Product nodes also made networks smaller (K5, L2).** The smallest size
at which at least 8 of 10 runs learned the task fell from 8 to 4 nodes on
the calculator task and from 6 to 3 on B1 (one layer). With two layers it
fell from 16 to 8 on B2 and from 16 to 6 on B4. Product nodes did not help
the shared ladder network (M4).

### Result 4. Growing a network from one node, with weight decay, finds rules that a large network does not (M2, L1)

**What was done.** Four kinds of task were used. A third of the questions
of each was held back. The held-back share answered right was measured at
the moment every training question was right. Weight decay is a small pull
of every weight toward zero at each step. Ten runs each.

**Result.** On sums and differences of the digits 0 to 7, a network of 20
hidden nodes answered 0.03 to 0.05 of the held-back questions. A network
grown from one node with weight decay, stopped at the first size that fit,
answered 0.35 to 0.46 with 2 to 3 hidden nodes. The coordinator's rerun
on ten other runs gave 0.28 against 0.02, 0.44 with stronger decay and
0.52 when the network waited longer before adding a node. On comparisons
(less, equal, greater) the figures were 0.75 to 0.79 for the large network
and 0.90 to 0.94 for one hidden node (coordinator: 0.77 and 0.92).

**What does not help.** A network fixed at 3 or 4 hidden nodes from the
start mostly failed to fit at all. Squeezing a network that already has 20
nodes changed nothing, because it is right on its training questions
within tens of steps. On the calculator task (held-back pairings of
operator and number) no size or pressure beat always giving the commonest
answer (0.14 to 0.28 against 0.24). On the pointer task a plain network
scored 0.00 to 0.04 at every size. Training on long after the fit raised
held-back sums only from 0.04 to 0.14 over 40,000 steps, at about 700
times the work (M2).

**Why we believe it.** It was seen on forty runs over four sets of runs,
always in the same direction, though the size of the gain ranged from 0.28
to 0.52. A related result (L1) found the same thing in another setting: a
network with 20 hidden nodes memorised every training sentence in about
70 steps and answered held-back sums at 0.04, while the commonest answer
alone scores 0.05, and a network squeezed to 4 hidden nodes with weight
decay reached 0.42.

**What it means.** The network with the least work is also the one that
generalises, where a small rule exists and the network has the parts to
express it. That argues for building networks up from nothing. It does
not help where the parts are missing.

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
nodes learned them at 5.4 and 6.5 times. A window of 3 symbols and no
memory learned them on 0 of 10 runs.

**What was learned.** Held-back sums were answered at 0.03 with room to
spare, and at 0.28 to 0.49 with the hidden layer squeezed to 4 nodes (M1).
Longer sentences, such as `a + b + c = d` after two-term sums, were not
answered at all. One real case of carry-over between kinds was found:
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
| ReLU nodes with a gate and a cost on activity make each task fire about 8% of a shared network | 99% for tanh, 48% for ReLU alone | K4 |
| A learner that picks its own next task by learning progress beats a fixed easy-to-hard order, mostly by not training tasks already learned | 3.06 against 4.21 (thousand million operations, median) | K3 |
| Going back only to a task that has slipped matches practising everything, at about a fifth of the work | 0.950 for 178,000 against 896,000 | E1 |
| Cross-entropy loss fixed the "one question wrong" failure of squared error | 120 of 120 runs learned, against 55.8% of runs with squared error | C1 |
| A growth rule that adds a node when learning stalls learns tasks that gradient descent alone cannot | "Same" on 10 of 10 runs against 0 of 10 | C2 |
| The Connect Four champion plays as well from a picture of the board as from symbols, once a reader has been trained on about 300 pictures | 0.705 either way | I1 |

## 6. What did not work

| The idea | What we expected | What happened | Finding |
|---|---|---|---|
| Freeze the nodes old tasks use, and let new tasks read them | The network would find the smallest shared size | Never reached 3 nodes on four tasks that fit in 3 (0 of 20 runs). Frozen networks of fixed size ran out of room | A2, A4, A5 |
| Teach 16 tasks to one network so that it costs less than separate networks (early version) | A saving | 5.6 to 6.5 times the work | finding B4, J7 |
| A stored vector at each node saying what it is for, used to wire, protect or switch nodes | Fewer nodes or better protection | No fewer nodes; protection kept up to 30 of 32 tasks against 32 for freezing; recomputing the vector was as good | C9, J2 |
| The same vector used as a key to a gate for held-back tasks | Better mastery | No better than a plain gate, at 1.4 to 1.7 times the stored numbers | J6 |
| A learned description of each task, to pick up a new task from half its questions | Faster learning of new tasks | 66% against 80% for a fresh network; 0.71 against 0.68 later | D4, J6 |
| A gate on a whole node, for tasks that seem to need multiplication | Smaller, cheaper bracket tasks | No saving; the network did not choose the operators as gates | J5 |
| Easier seeing tasks first | Cheaper board reading and counting | up to 45.7% of boards right against 52.1% from nothing; 63.3% against 63.6% for counting | I3, J9, K6 |
| A small game first, then Connect Four | A saving | Early head start that faded, and it was not a saving once the small game's games were counted | finding B8, J8 |
| Mixed lessons to hold the small game | Connect Four unharmed | The small game was held at 0.972 to 0.977, but Connect Four fell behind on all three runs | J8 |
| Growth rule that adds a node when stalled, in tic-tac-toe | Better than a fixed size | 0.90 to 0.94 against 0.98 to 0.99 | C3 |
| Blind search for learning rules | A better rule than ours | Tied it: 81% against 82% on unseen three-input tasks | F2 |
| A learner that picks tasks by learning progress would find the right order | The hand-written order | The order learned was no closer to it than a random choice was (0.78 and 0.79) | K3 |
| Sparse firing alone would put one network below separate networks | Lower compute | 1.76 and 1.12 times on the three-skill and random task sets, and 1.23 with gates | K4, L5 |
| Regions of the network that follow skills would arise by themselves | Overlap higher within a skill | 27% against 20% (tiny gap); with hard gates, 3.9% against 0.6%, still small in absolute terms | K4, L5 |
| Open weights for many unrelated tasks | Cheap, as for nested tasks | 49 to 69 times separate networks at 16 tasks, rising with every task | L6, M6, M7 |
| Product nodes in the shared ladder network | A clear saving | None; 1.5 times more with half product nodes in one layer | L4, M4 |
| Squeezing a network that already has room | Rules found | Nothing changed | M2 |
| A soft gate to close inputs | The same as a hard gate | 1.0% against 82.8% | M5 |
| Symbols learned alone answer sums never trained on | Some generalisation | 0.08 to 0.15, which is chance | K2 |
| Memory in hidden nodes for the symbol stream | A cheap form of memory | 5.4 to 6.5 times the compute of the window | M1 |
| Randomising Connect Four moves for the whole game | More varied games, faster learning | No better; four runs of one design ranged 0.077 to 0.219. The same sweeps twice returned "cannot tell", so they are paused | K7, L7 |
| One output per count, or per shape-colour pair | Unseen counts and pairs named | 2.2% for a count never shown; 0.0% for pairs never shown | L3 |
| A board reader trained on one view | It would survive a shift of half a cell | It broke at a shift of 3 pixels. Fixed by a first step that finds the board | I2, J9 |

## 7. Open problems, in order of importance

1. **Choosing, per task, between reusing old nodes and taking fresh,
   protected ones.** Reusing is far cheaper for nested tasks and ruinous
   for unrelated ones, and fresh nodes cost about as much as separate
   networks for unrelated tasks. A short trial could not tell the two
   kinds apart. Whether a hard gate that costs something to keep open can
   make the choice is untested (L6, M6, M7).
2. **Beating the best separate networks, not only matching them.** The
   one-network ratio is about 0.65 against separate networks of the same
   kind of node and about 1 against separate networks of product nodes.
   The open step is a shared network that uses product nodes without
   paying for a large second layer (M4).
3. **A network that finds the structure of a task for itself.** The best
   mastery results used an instruction, a code or a separation chosen by a
   person. The network failed in three rounds to learn an instruction for
   itself (J6, D4, D7). The hard gate found one separation (M5), and
   nobody yet knows whether it would find colour where colour does not
   come on its own planes.
4. **Answering what was never seen without being handed the right part.**
   The softmax group generalised, but its reuse at every position was
   given, not found (L2). Longer sentences than those trained are not
   answered (M1).
5. **Sparse firing that also saves work.** Hard gates can close 96% of a
   network, and it still costs 1.2 times separate networks, because each
   task keeps its own nodes. Savings need one node's work to serve several
   tasks (L5).
6. **Scale and noise.** Every network here is tiny except the Connect
   Four policy. The board reader fails with noise and lighting (K6, J9).
   Connect Four designs cannot be told apart at 3,000 games with four runs
   (K7, L7).
7. **Thin evidence.** Many results rest on three to ten runs and one
   agent's code (H3). The world model, which the project owner asked for,
   and a test of whether a softmax group over recent symbols helps longer
   sentences, are being run now and have no finding yet.
