# Vision: an intelligence that keeps getting better at learning

*Revision 4, draft of 13 December 2026, for the project owner to edit. It
does not replace `docs/vision.md` (revision 3, 12 December 2026). Where
revision 3 is still true, this draft keeps it, in the same order. Section 5
is new: it records the direction set on 12 and 13 December. Section 6
lists three hopes that the evidence so far goes against. The step by step
plan is `docs/roadmap.md`. The reference list of revision 3 is not
repeated here; it stays in `docs/vision.md`.*

*Finding numbers such as K1 or M4 refer to `wiki/Findings.md`, where the
evidence is set out. The report `docs/findings-report-draft.md` gathers
the main results.*

---

## How to read this document

Two kinds of statement are mixed in a vision, and the reader should be able
to tell them apart. This draft marks them.

- **[Aim]** marks something the project owner has said the project should
  do or become. Aims are not conclusions from experiments, and the
  experiments cannot overturn them. They can show that a route to an aim
  does not work.
- **[Reading]** marks the coordinator's reading of the evidence so far:
  what the experiments seem to say, with the finding number. A reading can
  change when a new result arrives. The coordinator drafted this document,
  so every sentence that is not marked [Aim] is either a reading, a
  description of the method, or a statement kept from revision 3 and
  marked as such.

Sections 1 to 4 and 6 onward keep revision 3's text where it still holds,
shortened. Sentences kept unchanged from revision 3 carry no mark.

---

## 1. What we want

[Aim] A self-contained intelligence with five properties.

1. **It learns fast, and faster each time.** Every skill it masters makes
   the next related skill cheaper to learn, the way a person who can
   already walk learns to skip in an afternoon.
2. **It keeps what it knows.** Learning a new skill does not erase an old
   one.
3. **It is efficient.** It uses the smallest network, the fewest examples
   and the least compute that the skills actually require. Getting more
   capable and getting more efficient are both progress. Since 12
   December the word "efficient" has a definition: **work**, the number of
   multiplications and additions actually performed plus the number of
   stored numbers, weighted 60 to 40 (see 5.3).
4. **It improves itself every day, without end.** Research runs around the
   clock on a machine we already have: experiments are run, results are
   logged, reports are sent, and the system asks a person for direction
   when it needs it.
5. **It does not depend on an outside language model forever.** Today a
   large language model designs the experiments. Over time the system
   should learn the same things for itself (how the physical world works,
   mathematics, logic, language, culture, taste) until the outside model
   is no longer needed. The relationship is meant to go the way a parent's
   does with a child: less supervision every year.

People decide what the system values. That stays true for as long as the
question has meaning.

[Reading] After nine rounds of experiments the first three properties are
being measured, and the other two are not yet. Property 1 has one clear
case (a task learned in far fewer steps because an earlier task was
learned, finding B1) and one clear limit (it holds for tasks that
contain one another and not for unrelated tasks; L6). Property 2 holds when old tasks are protected, reviewed or kept in the training mix, at a cost that is the subject of section 5.5. Property
3 is now the subject of most of the work. Properties 4 and 5 are the
swarm itself and its slow handover (section 9).

---

## 2. Why: the world does not hold still

*Kept from revision 3, shortened.*

Today, deployed neural networks are static. We fit the weights of a network
to a set of training data and then freeze it. Reality is not frozen, and
neither is any intelligence that lives in it. A strategy that worked in the
past usually stops working: resistance to penicillin, a financial edge that
decays, a technology that is overtaken. Biological evolution works through
random variation and through variants that reproduce more. Human culture
adds a second, faster layer on top. We take it as self-evident that a
system must adapt or become irrelevant.

For a designed intelligence this means the environment will move. A problem
that matters today is trivial tomorrow. Adapting may require changing not
only the weights of a network's connections but the shape of the network
itself.

The most adaptive intelligence we know is the human brain. Its large-scale
structure is fixed within a lifetime. Its connections are not: their
strengths, their number, and the amount of brain given to each job all
change with use. Three speeds of change appear in biology and culture.

| Speed | What changes | In this project |
|---|---|---|
| Slowest, across generations | The design of the network | Changing the network's shape |
| Middle, across a culture | What is taught, and in what order | The schedule of tasks |
| Fastest, within a lifetime | Connection weights; connections growing and being pruned | Learning rules |

---

## 3. Two questions, two streams of research

The work is split into two streams that run at the same time.

**Stream A: learn faster each time.** *Can one network learn task after
task, needing less training for each new one?* This stream trains real
policies (a policy is a trained network that chooses actions) on real
tasks, starting with the game Connect Four.

**Stream B: growing networks.** *How can a network take on new tasks by
changing its own shape and connections, without forgetting what it already
knows? How few rules does that take, and how far do those rules stretch as
tasks get harder?* This stream starts from almost nothing: networks of two
or three neurons (a neuron is one artificial unit; a hidden neuron is one
between the inputs and the answer) and tasks such as "is this the same as
that?". It looks for a **teaching strategy**: a small set of rules for when
to add a neuron, when to add or remove a connection, when to change a
weight, and what to practise next.

Revision 3 gave the streams three and four agents each. Stream B's
experiments finish in seconds and Stream A's take hours, so the work has
moved toward Stream B: Connect Four had one agent in each of rounds five to seven and none in rounds eight and nine. [Reading] This is how the
streams were meant to feed each other. The rules found in Stream B are
meant to be tested at real size in Stream A, and one such test has been
made (the small game first, then Connect Four; section 7).

---

## 4. The strategy on one page

*Items 1 to 7 are kept from revision 3, with updates marked.*

1. **Measure against something the learner cannot touch.** Every task has a
   fixed yardstick outside the system being measured. For the small
   tasks the yardstick is exact: every question of a task is listed, so
   "learned" means every question is right.
2. **Be as simple as possible without giving up performance.** Start with
   the plainest thing that could work. Add a part only when a measurement
   shows it wins. [Reading] This has been tested and has held: the plain
   cross-entropy loss removed a failure that a growth rule had been built
   to cure (C1), and "do not train a task that is already learned"
   accounted for most of the benefit of a learner that chooses its own
   next task (K3).
3. **Work at both ends at once.** Tiny networks and tiny tasks at the
   bottom, real games at the top.
4. **Skills must compound, and we measure that directly.** Protecting old
   skills by making new ones harder to learn is not a solution. We want
   each skill to make the next one cheaper. The measure is now the
   **learning compute ratio** (section 5.5).
5. **Find a way of training that works for every skill.** Language models
   succeeded first because language came with a perfect exercise: predict
   the next word. We need an exercise that works across skills, keeps
   working at scale, and does not need a language model to supply it. Our
   candidates are tasks whose answers can be checked exactly, playing
   against oneself, and predicting what happens next.
6. **Let the research run itself, and shrink the outside model's share of
   it.**
7. **People set the values and can step in at any time.**

---

## 5. The direction set on 12 and 13 December

This section is new. The project owner set the aims below in answers to
questions on those two days, and the swarm has been testing them since.
Each part gives the aim first, then what has been found.

### 5.1 One fixed set of inputs and outputs, shared by every skill

[Aim] A person sings, speaks two languages with one voice, and walks, runs
and skips with one pair of legs. A new skill should not come with a new
limb, nor with a new sense. So the network should have a fixed set of input
channels and a fixed set of output channels, shared by every skill. A
**channel** is a named group of input or output neurons that carries one kind
of information, such as symbols, a picture or a yes-or-no answer.

[Reading] One set of answer neurons can serve many tasks, but only if the
task can flip the sign of a hidden neuron. With eight tasks and four hidden
neurons, one shared answer neuron learned all eight on 10 of 10 runs when the
task multiplies each hidden neuron by a number from -1 to +1. A separate
answer neuron per task did it on 9 of 10, the task given as extra inputs on
4 of 10, and a multiplier limited to 0 to 1 on none (D5; the coordinator's
repeat gave 10, 8, 4 and 0). On the whole 16-task ladder, one yes-or-no
output and one number output kept all 16 tasks on 10 of 10 runs (J7), and
sharing answer neurons between the four bracket tasks lowered the compute of
the one network from 0.94 to 0.79 times separate networks (L4).

[Reading] How the task is named matters as much as the shared outputs.
When tasks were described by an instruction built from parts that other
tasks share, a network answered tasks it had never been trained on:
83% to 86% on 6 held-back tasks of 32 (D6), and 0.99 on 30 held-back
tasks of 144 (J6). A free label for each task carried nothing to a new
task (D7). The limit is that a person wrote the instructions. The network
has failed in three rounds to learn such a description for itself (D4,
J6). Naming the task without a person is therefore the first open
problem of this line.

### 5.2 An ordered list of tasks for each sense, joined through shared codes

[Aim] Each sense has its own ordered list of tasks, from trivial upward,
as the symbolic channel had copy, not, and, or. The lists are joined
where they meet. A picture of three lines and the number 3 should come to
mean the same thing to the network.

| Sense | First rungs built | Joined to numbers by |
|---|---|---|
| Symbols | The task ladder of 16 tasks, from copy to the bracket tasks | Itself |
| Seeing | Patches (edges, brightness), counting lines, shape and colour, a Connect Four board read from a picture | Counting lines as a number |
| Hearing | High or low, rising or falling, loud or soft, counting beeps, speed | Counting beeps as a number |

[Reading] The join has worked each time it was tried. A reader that outputs
a number can be placed in front of tasks that already know "less", "equal"
and "add" on numbers, with no labelled examples for the pair. For seeing:
93.5% of 2,000 held-back pairs for "which picture has more lines" (K6). For
hearing: 97.9% for "which clip is faster" (M3). A reader of digit pictures
gave 98.4% on "equal" and "less" pairs (J9). Labelled pairs alone needed
about 1,000 examples to catch up (K6).

[Reading] The ordered lists of tasks themselves have given a mixed result. Easier
seeing tasks first did not make board reading or counting cheaper in three
attempts (I3, J9, K6). In hearing they did, once: counting reached 85% in
200 steps after five easier rungs, against 550 from nothing, but teaching
the rungs cost about 800 steps to save about 350 (M3). The hope that a
meaning is shared across senses is only weakly supported: the same number
in three channels set partly the same hidden neurons going, 49% of the time
against 14% by chance in the first test (K6), and 36 to 39% against 30 to
31% in hearing, which is inside the spread between runs (M3).

All of this is on pictures and sounds made by code. Noise and lighting
break the board reader (K6, J9).

### 5.3 Work: compute and memory

[Aim] The cost to minimise is work. **Compute** is the number of
multiplications and additions the computer actually performs, in training
and in testing. **Memory** is the number of stored numbers. Compute and
memory are combined 60 to 40, each measured against a reference run. A
part of a network that does not fire costs nothing.

[Reading] Counting work this way changed what we learned. An early count
charged for every connection whether or not it did anything, and about
half of one early cost figure (the task ladder at 5.6 times separate networks)
was the way work was counted (finding B7). Under the new count, a network whose
neurons are never silent, as with the tanh activation function, cannot be credited for using only part of itself (J2, J3).

### 5.4 Sparse firing, and regions

[Aim] Only the part of a network that a question needs should fire, and
regions of the network should come to belong to skills, as areas of a brain
do.

[Reading] No separate reward for sparse firing is needed, but a cost on
activity is. With ReLU neurons (which output zero for a negative total), a
gate per task and a small penalty on activity, each task fired about 8% of
a shared network, against 99% for tanh and 48% for ReLU alone (K4). With a
hard gate (exactly 0 or 1) per task and neuron, a task could switch off
about 96% of a network of 256 neurons before anything was computed, and
regions then followed skills: two tasks of one skill shared 3.9% of their
open neurons, two tasks of different skills 0.6% (L5).

[Reading] Sparse is not the same as shared. Each task kept about as many
neurons (9.2) as it needs alone (7.5), so multiplications per question
stayed at 1.23 times separate networks and none of ten runs was below 1
(L5). A wide network with closed gates behaves like separate networks
stored in one place. To do less work than separate networks, one neuron's
sum has to serve several tasks.

[Reading] The Connect Four champion fires sparsely without being asked: 12.6%
of its 8,320 units on a given position (J3). Watching which neurons fire
identifies the neurons a task uses well once neurons can be silent (0.97
against 0.5 for chance in K4), and not at all in tanh networks (0.51 to
0.60, J2).

### 5.5 The one-network milestone

[Aim] The project owner named this a huge milestone: teach many skills to
one network with less work than teaching them to as many separate
networks, and keep every task right. The owner expected it to be
reachable.

[Reading] It has been reached, narrowly, and only for a kind of task
that we should name exactly. Tasks nested inside one another, in
easy-to-hard order, with weights left open and no training of a task
already learned: one network cost 0.85 times separate networks on the four
bracket tasks (K1; 0.71 before the coordinator's audit of the learning
rate) and about 0.85 on all 16 tasks of the task ladder, below 1 on 33 of 40
runs, with 0.35 times the stored weights (L4). Against separate networks
built from the same kind of neuron, a wider tuning gave 0.68 and 0.62 on two
sets of runs (M4). But when the separate networks may use product neurons
(a neuron whose output is the product of two weighted sums), they become as
cheap as the one network: 0.95 and 1.01 (M4).

[Reading] For tasks that do not contain one another, the learning compute ratio is far above
1 and rises as tasks are added: 2.3, 4.7, 13 and 49 for 2, 4, 8 and 16
different operations on the same two numbers (L6). The cause is that old
tasks slip and have to be taught again, about 8 times in the fourth stage
and 100 times in the sixteenth (M7). Fresh, frozen neurons for each new task
keep the learning compute ratio level at about 0.7 as tasks are added, but that is
separate networks stored in one place (M6). The wanted learner reuses
where a new task builds on old ones and takes fresh neurons where it does
not, and chooses between them itself. A short trial could not make the
choice (M6).

### 5.6 Curiosity: a rule that chooses the next task

[Aim] The system should come to want to learn. A rule inside the system
should choose the next task, in place of the coordinator doing it. The
coordinator's first proposal, in answer to the owner's wish for a learner
that asks for problems only a little harder than it can solve, is to train
the task whose loss has been falling fastest, so that a task already learned and an impossible task are both left
alone.

[Reading] Choosing beats a fixed order, but mostly because it stops
training tasks already learned. On the task ladder, learning progress cost 3.06
thousand million operations (median), a random task among those not yet
learned 3.10, and the fixed easy-to-hard order 4.21 (K3). The rule did not
rediscover the hand-written order, and the order barely mattered once
learned tasks were skipped. The stall signal does point at the right
tasks: with only 12 hidden neurons, the first task to stall was the
calculator or a bracket task on 10 of 10 runs, and a network that started from 4 hidden neurons and added a neuron at each stall learned all 16 tasks at 22 hidden neurons, against a fixed 40, at about four times the work (K3).

### 5.7 A world model as prediction

[Aim] Predicting what comes next (the next picture, the next symbol, the
next position of a ball) is one more skill with an answer available for
free. A network that has learned it has neurons that stand for how the world
changes, and a new skill can reuse them, which is the route to needing
less trial and error. This is the claim in section 6 of revision 3 (Stream
A), now stated for the small networks as well.

[Reading] There is no finding yet. An agent is testing whether a small
network can predict what happens next in a tiny physical world and whether
that prediction lets a control task be learned with less trial and error.

### 5.8 Language as one skill among many, reached through next-symbol prediction

[Aim] Every exact task is already a next-symbol problem: "2 + 3 =" followed
by 5. Language is the most general way of telling a network which task is
meant, and it should enter as one skill among many, and not as the thing
the system is built around.

[Reading] On a small language of 235 arithmetic sentences, one network
learned to give the last symbol of every sentence one symbol at a time, on
10 of 10 runs, when it was given the inputs of the last 4 symbols (1.14
times the compute of fixed positions). State carried between steps inside hidden neurons
cost 5.4 to 6.5 times as much. A window of 3 symbols and no state carried between steps both
failed (M1). This is the form a language model's context takes, and it
bears out the owner's caution about recurrent memory.

[Reading] What the network learned does not reach far. With room to spare it
memorised the training sentences and answered 0.03 of held-back sums. Grown
from one neuron with weight decay, it answered 0.35 to 0.46 (M2). Sentences
longer than those it was trained on were not answered (M1). The learned
vectors of the digit symbols lined up in order of value where the task
needs order (rank correlation 0.97 for "less", 0.81 for "add", and no
order for "equal"), which supports keeping one learned space for meanings
(K2). Symbols alone could not answer sums never seen, and symbols fitted
onto a network that already knew numbers answered 0.47 of them, against
0.07 for a shuffled control (K2). Meaning learned through one channel
carried partly into another.

### 5.9 Attention to arise from parts

[Aim] Attention should not be bolted on. The parts it needs should be
available, and a growth rule scored on work should choose to build it
when a task needs it.

[Reading] Attention needs three things: a score made by multiplying two
quantities, shares that add up to one, and the same small circuit reused at
every position. The first two now exist and the third does not arise by
itself. A product neuron halved the networks for the calculator task (8 to 4
neurons) and for bracket task B1 (6 to 3) in one layer, and two layers of them halved B2 (16 to
8) and B4 (16 to 6) (K5, L2). A softmax group (an activation function
over a group of neurons whose outputs add up to one) answered held-back
pointer-and-item pairings at 1.00 on 10 of 10 runs, where networks of adding
neurons, gated neurons and product neurons scored about 0.00 (K5). A growth rule
chose a softmax group by itself, but only when it was scored on held-back
pairings, and the reuse of one circuit at every position was given to
it and not found (L2). A hard gate with a cost on open gates found for
itself which inputs to ignore (M5). So the parts are identified and the
growth rule does not yet assemble them unaided. An agent is now testing
whether a softmax group over recent symbols lets the arithmetic language
answer longer sentences.

---

## 6. Hopes the evidence so far goes against

[Reading] Three hopes in revision 3 and in the early plan are not
supported. In each case the evidence is about small networks, and is
stated as it stands.

1. **A vector at every neuron saying what the neuron is for.** The simplest form
   did not improve growth or protection (C9), recomputing the vector when
   needed is as good as storing it (J2), a vector used as a key to a gate
   did no better than a plain gate and cost 1.4 to 1.7 times the stored
   numbers (J6), and watching which neurons fire beat every vector once neurons
   could be silent (K4). The record a neuron vector keeps is accurate; it is
   just not worth storing.
2. **Easier tasks first, in general.** For seeing it gave no gain in three
   attempts (I3, J9, K6), and for hearing it gave one gain that cost more than
   it saved (M3). It does pay where tasks are nested, since hardest first cost 1.28 and 1.63 where the usual order cost 0.64 and 0.83 (L6) and a
   random order cost 2.24 against 0.79 (L4). Order is a tool for nested
   tasks and not a general law.
3. **Open weights for unrelated tasks.** Leaving every weight free works for
   nested tasks (K1, L4) and costs 49 to 69 times separate networks at 16
   unrelated tasks, rising with each task added (L6, M6, M7). Freezing the
   neurons that old tasks use, with fresh neurons for the new task, held the cost
   flat for unrelated tasks (M6, L5). The owner is undecided between
   freezing and open weights and asked for evidence. The evidence is that
   each wins on one kind of task, and the choice between them is the main
   open problem.

---

## 7. Stream A in detail: learn faster each time

*The claim and the reasoning are kept from revision 3.*

> If one network learns task A and then learns a related task B, it
> learns B in far fewer exposures than a network taught nothing first would.
> The saving grows as more tasks are learned.

[Reading] On Stream B's small tasks this holds in the cases described in
5.5. A new task that can be read off an existing neuron is learned about
twenty times faster and needs no new neuron (5 to 7 steps against 106 to 131
from nothing, finding B1). A new task that needs something the network
does not have gets no help (105 against 106 steps, finding B2).

[Reading] On games the evidence is thinner. A network that had learned
tic-tac-toe reached 0.95 on a related falling-piece game in a median of
5,760 games against 11,520 from nothing, on 3 of 3 paired runs (finding B3). One
network trained on three in a row on a 4 by 4 board and then on Connect
Four reached a score of 0.20 in 600 to 1,200 games against 1,600 to 2,200
from random weights, but the runs from random weights were level or ahead by
2,400 games (finding B8), and counting the small game's own games the head start
was not a saving (J8). Lessons held the small game at 0.972 to 0.977
and slowed Connect Four on all three runs (J8).

### Where Stream A stands

One task so far, Connect Four, chosen because the game is solved and so has
a perfect scorer. The yardstick is 168 games against perfect-play
opponents that search 1 to 6 moves ahead, scored with no search by the
policy. A score of 1.0 cannot be reached.

| Player | Score |
|---|---|
| Random | 0.000 |
| Solver searching 4 moves ahead | 0.488 |
| **Our best policy, no search** | **0.705** |
| Solver searching 8 moves ahead | 0.717 |
| Solver searching 10 moves ahead | 0.830 |

[Reading] The 0.705 was the best of 220 tries on the openings used to pick
it. On 120 openings never used for selection it scores 0.600 (G1). A person
played it three times and lost all three. Two networks trained from random
weights in about 9.5 to 9.8 hours score 0.610 and 0.609 on the same fair
test (G3). The champion has 764,872 weights and a network of 81,885
reaches the same strength (J3). Comparing designs by single runs is not
possible: four runs of one design at 3,000 games ranged from 0.077 to 0.219
(K7), and a second attempt with four runs per design could not separate
them either (L7). Connect Four sweeps are paused until a specific question
needs them.

Mastery on this yardstick is defined as 0.90 against every opponent on the
solver ladder. We are not there.

### The skill list for Stream A

*Kept from revision 3.*

1. Connect Four, then its close relatives (other board sizes, three in a
   row, tic-tac-toe).
2. Checkers, then chess.
3. Arcade games learned from the screen.
4. Simulated physics: balance, walking, throwing.
5. Mathematics.
6. Easy language, then harder language.
7. Worlds with other agents, where trust and reputation matter.
8. Virtual worlds, then real robots. Simulated conversations, then real
   ones.

[Reading] The skill list has not moved past its first skill (rung 1). The channel work in 5.2 is
the beginning of "one set of eyes": a reader that first finds the board
reads it anywhere in the picture, 96.5% of boards right (J9), and the
unchanged champion plays at 0.685 behind it against 0.705 from symbols
(J9). Learning to play straight from pictures scored 0.202 with 10,000
pictures (I2), which supports two steps: one skill turns the picture into
symbols, and another works on symbols.

### Motivation: what is worth practising

*Kept from revision 3 and now tested in 5.6.* Compute goes to the tasks
where the network is improving fastest. A task already learned and an impossible
task are both boring, because neither is getting better. When progress is
flat on every task, the system has outgrown its tasks and asks a person for
harder ones.

---

## 8. Stream B in detail: growing networks

*The questions, the operations and the representation text are kept from
revision 3. Updates are marked.*

### The questions, in order of purpose

1. To master a new skill, what change does the network need?
2. Is the network full?
3. Where do the existing skills live?
4. What did the change do to every other skill?
5. Is any part idle?
6. Does a very small network break on inputs it was never taught?

[Reading] Question 2 is answered by a stall signal: a neuron is added when
the count of wrong answers has stopped falling. Growth from a stall, then
removal of what is idle, reached the smallest known network on 180 of 180
runs on small logic tasks (C2). Question 3 is now answered by watching
which neurons fire where neurons can be silent, and by switching a neuron off
where they cannot (K4, J2). Question 6 has an answer that surprised us: a
small network grown from one neuron with weight decay answered ten times
more held-back sums than a large one (0.35 to 0.46 against 0.03 to 0.05), and
the largest gain comes from growing and not from squeezing (M2).

### The basic operations

Revision 3 listed ten ways to change a network: add or remove a neuron, add
or remove a connection, strengthen or weaken a connection, raise or lower a
bias, raise or lower plasticity. Two operations have since been added,
setting a neuron's activation function and changing a neuron's vector. The
second is of doubtful use after section 6.

The standard training method, gradient descent, uses only the operations
that change weights and biases, and cannot change a network's shape.
Growth rules supply the other operations.

### How a problem is posed is part of the problem

[Reading] This has been the strongest single lever. How a task was shown
changed results every time it was varied, often several-fold (D1): 19
against 30 hidden neurons for 32 tasks; 5 of 5 runs against 0 of 5 on the
stones game. Codes centred on zero beat 1 and 0 (D2). No single way of
showing numbers is best (D3). The form of an answer decides what can be
answered unseen: one output per count named a never-shown count 2.2% of the
time, and one number named it 75.7% (L3). In every case a person chose the
form, so the question of how a network could find a good representation
for itself remains open.

### The task list for Stream B

The task ladder now has 16 rungs: copy, not, and, or, same, different, a
three-term expression, equal, less, one more, add, a calculator task, and
four bracket tasks. Memory tasks have a first rung: one connection with a
delay learned "is this input the same as the one before?" on 10 of 10 runs
and nothing did without it (C8). Small games are the meeting point with
Stream A.

[Reading] The bracket tasks are far harder than everything below them.
Plain training never learns them. A per-connection step size (Adam)
got all 486 questions of B3 right with 128 hidden neurons on 5 of 5 runs
(C6), and later experiments needed 24 neurons with cross-entropy loss (J5).
Product neurons needed 6 to 10 (L2).

### A teaching strategy is rules plus a schedule

Revision 3 described rules for changing the network and a schedule of
tasks, written in a formal language that a program runs.

[Reading] The formal language has expressed six standard optimisers
(gradient descent, momentum, RMSProp, Adam, AdamW, sign descent) to within
10^-14 of PyTorch's own, which lets any way of changing weights that people
use today be compared fairly with new rules (C7). Writing rules as data
caught an ordering slip that accounted for about 84% of an early damage
figure (H1). A blind search over strategies tied the best hand-written rule
and did not beat it: 81% against 82% on held-back three-input tasks (F2). A
search finds whatever the score rewards, and a ranking made from one run is
mostly luck (F3).

### Brute force is allowed at the bottom

*Kept from revision 3.* On a network of five neurons a trial takes a
thousandth of a second, so we can try millions of candidate rules and see
what emerges. A rule counts only if it works on tasks it was never selected
on, and a rule found at the bottom must still earn its place at real size.

### Working on several things at once

*Kept from revision 3 and unchanged.* Further out, the system should break a
problem into parts and work on them at the same time, each part a task with
its own reward, passing information to each other and sharing one
network. [Reading] Nothing here has been tested.

### Has this already been done?

*Kept from revision 3.* No. The pieces exist and the whole does not. The
warnings from that literature still stand: a large network of fixed
size that keeps revisiting old tasks beats most growth methods; a rule
found by search can fit the tasks it was found on; locating where
knowledge sits in a large network is unreliable; and any system that can
edit its own scorer will learn to cheat. [Reading] The first warning has
a direct echo in our results. Open weights with lessons on old tasks beat
freezing when the network cannot grow (A5), and freezing beats lessons on
unrelated tasks (M6).

---

## 9. How the research runs

*Kept from revision 3, updated.*

### A swarm of agents on one machine

Agents are language-model sessions that read the record, choose an
experiment, run it and write down what happened. They run on one machine
with 16 processor cores and no graphics card, in rounds of about two and a
half hours. Each agent owns one question and one folder.

| Who | Job |
|---|---|
| The person | Sets values and direction. Reads the status page or asks. |
| The coordinator | One session. Assigns work, repeats one headline of every result on runs the agent did not use, keeps the status page, writes the wiki. |
| The agents | Each owns one question and one folder. They share findings through the message board. |

### The shared record

The message board, the experiment protocol (every experiment is written
down before it runs, with a prediction a program can check, and its
verdict is computed afterwards), the status page, and the component
library.

[Reading] The repeat by the coordinator has changed headline results
several times. The cost of one network on the four bracket tasks fell from
0.71 to 0.85 when each side was given its own best learning rate (K1). The
whole-task-ladder learning compute ratio was corrected from 0.85 to about 1 when separate networks
were allowed product neurons (M4). The Connect Four champion's score of 0.705
became 0.600 on openings it was not chosen on (G1). A day's work on
Connect Four designs could not be told from the spread between two runs of
one design (K7, L7).

[Reading] New rules adopted from these corrections: give the separate
networks every trick the shared learner gets; report the learning compute ratio as tasks are
added and not at one number; report accuracy on held-back questions beside
the commonest-answer baseline; use at least four runs per design on
Connect Four; and charge a choosing rule for its own trials.

### Handing the language model's jobs to the network

The plan is to hand over jobs one at a time, each when the network can be
shown to do it at least as well:

1. Choosing what to practise next (the schedule of tasks).
2. Choosing which operation to apply to the network.
3. Proposing the next experiment.
4. Language itself.

[Reading] Job 1 has a first small version in the learning-progress rule
(K3). Job 2 has a first small version in the growth rule that chooses
between adding neurons and product neurons by the fall in loss per unit of
work (L2). Jobs 3 and 4 have not started, apart from the arithmetic
language in 5.8.

---

## 10. Tenets

*Kept from revision 3.*

1. A fixed yardstick outside the learner, for every task.
2. As simple as possible without giving up performance.
3. One change at a time, written down before it runs.
4. Keep everything. A failed idea is a result.
5. Diagnose before changing anything expensive.
6. Published work is inspiration, not a fence.
7. Plain names, and a version on every part.
8. No trade between old skills and new ones.
9. Close the loop first.

---

## 11. What experience has already taught us

*Kept from revision 3, with additions from the last two days.*

- **Measuring against yourself goes nowhere.**
- **The plain version usually wins.** [Reading] Again: cross-entropy loss
  (C1), "do not train what is already learned" (K3), and a window of recent
  symbols against state carried between steps inside neurons (M1).
- **Read a score against a scale, and against what it was selected on.**
  [Reading] The champion's 0.705 was 0.600 on fresh openings (G1).
- **A network takes any shortcut the data offers.** [Reading] A shape
  output used colour as a hint because each colour came with only some
  shapes (L3). A network with room memorised its training sentences and
  answered nothing new (L1, M2).
- **Single runs mislead.** [Reading] Four runs of one Connect Four design
  differed by 0.14 (K7), and a lead of 0.12 on one run was 0.065 on four
  (L7).
- **A saving needs a fair opponent.** [Reading] The learning compute ratio fell
  from 5.7 to 0.85 over four versions of the learner, and fell to about 1
  when the separate networks were allowed the best parts (M4).
- **Be careful what a score rewards.** A search finds whatever the score
  rewards (F3).

---

## 12. Set aside for now

| Idea | Why it waits | What would bring it back |
|---|---|---|
| A simulated ecology, where policies compete for limited resources | A large building project with a known way of failing: evolution learns the quirks of the simulation | Variety among policies collapsing in a way a league cannot fix |
| Robots, self-repair, physical self-sufficiency | The far end of the vision | Not on the present plan |
| Connect Four design sweeps | Twice returned "cannot tell" at 3,000 games with four runs per design (K7, L7) | A specific question that four or more runs per design can answer |
| A stored vector at every neuron | Section 6 | A task whose questions are no longer available, so the vector cannot be recomputed (J2) |
| A network that learns to rewrite other networks | Stream B starts with rules by hand and by search | Simple rules stop improving |

---

## 13. The long view

*The closing ambitions of the original essay, kept as motivation. Nothing
here directs near-term work.*

Different versions of such an agent could live online, in a robot, or across
a network of physical agents. An entity that can modify itself should be
able to learn ever more skills, move its intelligence to new kinds of
hardware, and link its abilities with others. We as humans are early
versions of what we will become and of the entities we will create. A
worthy grand challenge in this direction: a system that supplies itself
with energy and repairs itself indefinitely, with no human help.
