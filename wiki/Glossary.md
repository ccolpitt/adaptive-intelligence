# Glossary

Every term used in the reports, in plain words. If a report uses a word that
is not here, that is a fault in the report. See also [[Home]].

## The network

**Network.** A set of artificial neurons wired together. Numbers go in at one
side, pass through the neurons, and numbers come out at the other side.

**Node (neuron).** One artificial neuron. It adds up the signals arriving on
its incoming connections, adds its own bias, and squashes the total into a
fixed range. In the reports "node" almost always means a **hidden node**.

**Input node.** A node that only holds a number we put in. A task with three
true-or-false inputs has three input nodes.

**Output node.** A node whose value we read as the answer. Each task has its
own output node (see "How the network knows which task" in
[[How a network is taught here]]).

**Hidden node.** A node between the inputs and the outputs. Hidden nodes are
where the network builds the intermediate ideas it needs. "The network has 19
nodes" means 19 hidden nodes. The count of hidden nodes is our measure of how
large a network is.

**Connection.** A wire from one node to a later one. It carries the first
node's value, multiplied by the connection's strength.

**Strength (weight).** The number on a connection. It can be positive or
negative. Learning mostly means changing strengths.

**Bias.** A number each node adds to its total before squashing: its built-in
lean toward being on or off.

**Activation function.** The curve a node applies to its total. Three are in
use: **tanh**, which gives a value between -1 and +1; **sigmoid**, which
gives a value between 0 and 1; and **ReLU**, which gives zero for a negative
total and the total itself otherwise. Every hidden node in the growing
networks uses tanh so far. The Connect Four network uses ReLU. (Earlier
reports called this the "squashing function", and the code's settings are
still named `hidden_squash` and `output_squash`; `hidden_activation` and
`output_activation` now work too.)

**Plasticity.** How easily one connection can be changed, from 0 (frozen) to 1
(free). A change to a strength is multiplied by its plasticity.

**The ten basic operations.** The only ways a network may be changed here:
add or remove a node, add or remove a connection, strengthen or weaken a
connection, raise or lower a bias, raise or lower plasticity.

## Tasks

There are three levels, and the reports use them strictly from 2026-12-12 on.
(Reports written before that said "skill" for what is here called a task.)

| Level | What it is | Example |
|---|---|---|
| **Skill** | A family of related tasks | Logic with two true-or-false inputs; arithmetic on small numbers; playing the piano |
| **Task** | One member of that family | "A and B"; "a plus b"; playing one sonata |
| **Question** | One set of inputs with its right answer | A is true, B is false, so "A and B" is false |

**Skill.** A family of related tasks. The skills so far: true-or-false logic,
comparing small numbers, arithmetic on small numbers, expressions with
brackets, the stones game, and three board games. Full list:
[[Tasks and skills]].

**Task.** One member of a skill, defined by a complete list of questions and
right answers. "Same" (are these two inputs equal?) is a task within the
skill of two-input logic.

**Question.** One set of inputs together with its right answer. The task
"and" has four questions: (false, false) gives false, (false, true) gives
false, and so on. A question is simply answered right or wrong.

**Truth table.** The complete list of questions and answers for a
true-or-false task.

**Three-input task, four-input task.** A true-or-false task whose questions
have three (or four) true-or-false inputs. A three-input task has 8
questions, a four-input task 16, a five-input task 32. The inputs are not
numbers to be added; each is just true or false.

**Random task.** A task whose truth table was drawn by coin flip. Example
with three inputs a, b, c, listing the answer for each of the eight input
combinations from (false, false, false) to (true, true, true): true, false,
false, true, false, false, false, true. It has no short description in
words. Random tasks are used when we need many tasks (for example 32)
without hand-picking them.

**A task is learned** when every one of its questions is answered correctly.
Because every task lists every question, this is checked exactly.

**Mastery of a skill** is how well the network does across the tasks of the
family, including tasks it was not trained on. It is a share that approaches
100% and is the thing we ultimately care about. Most experiments so far
measured only whether individual tasks were learned, not mastery of a skill
in this sense.

**"Tasks learned 0.95".** An average over many runs: across all runs, 95% of
the tasks were fully learned at the end. It does not mean a task was 95%
right. (Older reports wrote this as "tasks mastered".)

**Kept.** A task is kept if it is still fully learned after later tasks were
taught.

## Running an experiment

**Seed.** The number that fixes the random choices in a run, such as the
starting strengths. "20 of 20 seeds" means the experiment was repeated 20
times with different random starts and worked every time.

**Step.** Showing the network every question of the current task once and
then adjusting it.

**Example.** One question shown to the network during training. An early
measure of cost, replaced by work.

**Work.** The cost we want to keep small. It has two parts. **Compute** is
the number of multiplications and additions the computer actually performs,
in training and in testing. A part of the network that does not fire costs
nothing. **Memory** is the number of stored numbers needed to keep the
network. They are combined 60% compute and 40% memory, each measured against
a reference run. The exact formula is in [[Formal definitions]].

**Work in older reports ("connection uses").** Before 2026-12-12, work meant
questions asked times connections in the network. It charged for every
connection whether or not it did anything, and it left memory out. Results
from rounds one to three use that older measure.

**Experiment.** A test that was written down before it ran: the question, the
prediction, the arms, the seeds, the budget, the exact command.

**Arm.** One of the things being compared in an experiment. The plain one is
the **control**.

**Verdict.** Computed by a program from the prediction and the numbers:
**supported** (the prediction held), **refuted** (it did not), or
**inconclusive** (too little data). "Refuted" very often means the agent's
guess was wrong, not that the experiment failed. The measured result is what
matters.

**Rechecked.** The coordinator ran the experiment's code again and got the
same numbers. Anything not marked this way is the agent's own report.

**Held back.** Tasks kept away from a search or a rule while it was being
found, and used afterwards to test it honestly.

## How the network learns

**Loss (older reports: "error").** A number saying how wrong the network's
outputs are on a task. Two kinds are used: squared error, and cross-entropy,
which is the default from round four because its correction does not fade
when an output is confidently wrong.

**Accuracy (older reports: "score").** The share of a task's questions
answered correctly.

**Gradient descent, backpropagation.** The standard way to train a network.
For every connection, work out which way its strength should move to reduce
the error, and move it a little. "Backpropagation" is the bookkeeping that
passes the error backwards from the outputs to the earlier connections. In
this project it does almost all of the learning.

**Gradient (older reports: "pull").** Which way, and how hard, a task wants
one connection's weight to move.

**Ablation effect (older reports: "dependence").** How far a task's accuracy
falls when one node is switched off.

**Attribution.** A cheap estimate of the same thing, read off during
training at no extra cost.

**Rule state (round three called this "memory").** Numbers a learning rule
keeps for itself between steps, such as a running average of past gradients.
It is bookkeeping. It is not memory of experience.

**Node vector.** A short list of numbers kept at each node that says what
the node is for: which tasks lean on it. See [[Node vectors and steering]].

**Weighted sum.** What a neuron computes before its activation function:
each input multiplied by the weight of the connection it arrived on, all
added up.

**Gate.** A connection that multiplies a neuron's output instead of adding
to its weighted sum. It is how the signal that says which task is being
asked can switch a hidden neuron on, off or upside down. Earlier pages
called this "steering". Worked example: [[Node vectors and steering]].

**Feeds.** Neuron A feeds neuron B when a signal can travel from A to B
along connections, either straight across one connection or through other
neurons on the way. "Everything that feeds an output" is every input and
hidden neuron with such a path to that output neuron. Exact definition:
[[Formal definitions]], section 8.

**The one-network milestone.** Showing that teaching N skills to one network
takes less work than teaching the same N skills to N separate networks, with
every task still answered correctly. Reached on 2026-12-13 against separate
networks of fixed, tuned size, on nested tasks (about 0.65 to 0.85 times;
findings K1, L4, M4). Not reached against separate networks grown from
small with a warm-up, which are cheaper (2.0 to 2.55 times; finding N4),
nor for tasks that are not nested (finding L6).

**Learning compute ratio.** The compute spent teaching a set of tasks to one
shared network, divided by the compute spent teaching the same tasks to
separate networks, one per task. Below 1 means the shared network was
cheaper to teach. Older pages call this "the ratio" or "the one-network
ratio". It is not a game score.

**Answering compute ratio.** The compute one shared network spends to
answer one question after training, divided by the compute the separate
network for that task spends on the same question. Today it is above 1:
1.2 to 1.9 for a bracket question and 7 to 9 for a question of a small
task (finding M4), because every question runs the whole shared network.

**Memory ratio.** The numbers the shared network stores, divided by the
numbers all the separate networks store together. Today it is 0.25 to 0.4.

**Builds on.** Task B builds on task A when answering a question of B
requires working out the answer to a question of A on the way. The exact
definition is in [[Formal definitions]], section 2.

**Hard gate.** A gate whose multiplier can only be exactly 0 or 1 (or -1,
0, +1). A closed hard gate switches its neuron or input off completely, and
nothing has to be computed for it. Soft gates, which can take any value in
between, did not close properly (finding M5).

**Product neuron.** A neuron whose output is the product of two weighted
sums of its inputs, where an ordinary neuron only adds. It halved the
networks needed for the calculator and bracket tasks (findings K5, L2).

**Softmax group.** A group of neurons whose outputs are made to add up to
one, so that they act as shares: how much weight to give each of several
items. It is the part that answered selection questions never shown
(finding K5), and it is the core of attention in a language model.

**Weight decay.** A small pull of every weight toward zero at each training
step. Together with growing a network from one neuron, it led to networks
that answer more unseen questions (finding M2).

**Nested tasks.** Tasks in which each one contains the one before it. The
bracket tasks B1 to B4 are nested: working out `(a op b) op c` contains
working out `a op b`. The one-network milestone has so far been reached
only on nested tasks.

**Fires, firing rate.** A neuron fires on a question when its output is not
zero. Its firing rate is the share of questions on which it fires. A neuron
that does not fire costs no compute. Tanh neurons always fire; ReLU neurons
and gated neurons can be silent.

**Task ladder.** The ordered list of 16 tasks, easiest first, on which one
small network is taught one task after another: copy, not, and, or, same,
different, three-term expression, equal, less, one more, add, calc, and four
bracket tasks (B1 to B4). Each task is a **rung**. What each task asks is in
[[Tasks and skills]]; what happened when one network climbed it is in
[[The ladder climb]]. Unless a page says "solver ladder", "the ladder" means
this one.

**Signed gate.** A gate whose multiplier runs from -1 to +1, so it can
reverse a node's effect as well as turn it down. Shared outputs needed this.

**Instruction.** The part of the input that tells the network which task is
meant. A **structured instruction** is built from parts that several tasks
share (for example "which basic function" and "which inputs are flipped").

**Mixed lessons.** A way of teaching tasks one after another with nothing
frozen: each step trains the new task together with the few old tasks
currently doing worst.

**Fixed size.** An experiment in which the network may not add neurons.
This is the honest setting for the question "limited neurons, unlimited
tasks".

**Reader (front end).** A small network that turns a raw signal, such as a
picture of a board, into the symbols another network works on.

**Stream.** A task whose question is a sequence of inputs shown one step
after another. Needed for memory.

**Channel.** A named group of input or output nodes that carries one kind of
information, such as symbols or a picture. See
[[Channels and shared outputs]].

**Step size (rate).** How far strengths move each step.

**Per-connection step size.** A step rule that gives each connection its own
step size from its recent history. The well-known version is called Adam. It
was needed for the bracket tasks.

**Saturated, flat output.** A node whose total is so large that its squashed
value sits at the edge of its range (+1 or -1). Its value then barely changes
when its inputs change. A "flat output" is an output node stuck like this.

**The fading pull.** With the usual error, the pull on a saturated output is
multiplied by nearly zero. So when an output is confidently *wrong*, almost
nothing pulls it back. See "wall one".

**Stall.** Learning has stopped making progress: the error is no longer
falling and the task is not mastered.

## Growing and protecting

**Growth rule.** A rule that adds a hidden node when learning stalls. The
first one was "grow when stuck".

**Lined-up node (aligned node).** A new node whose starting strengths are
chosen so that its output already matches the error that remains, instead of
being random.

**Remove what is idle (prune).** After mastery, delete nodes and connections
no task needs, checking that every task is still mastered.

**Depends on.** A task depends on a node if the task breaks when that node
is switched off. Found by **silencing** (switch each node off in turn) or in
one pass by the size of the task's pull.

**Freeze.** Set plasticity to zero on the connections coming *into* a hidden
node, so later learning cannot change what that node computes. Other tasks
can still *read* a frozen node.

**Read.** A new task reads a node when its output node has a connection from
that node. Reading is how tasks reuse each other's work.

**Freeze-and-read.** When a new task arrives, freeze the nodes old tasks
depend on, and let the new task read every existing node.

**One task per node (kept apart).** Each task gets hidden nodes of its own
and never touches another's. Safe, and nothing is shared.

**Shared node.** A hidden node that two or more tasks depend on.

**Together.** All tasks taught at the same time from the start.

**In sequence (one after another).** Tasks taught one at a time. This is the
case we care about, because in life tasks arrive over time.

**Rethink.** When a new task stalls, re-teach all tasks so far together for
a short while, allowing old nodes to change, before adding a node.

**Forgetting, slipping.** A task that was mastered and no longer is, after
something else was taught.

**Carry-over.** A new task is cheaper to learn because of tasks already
learned. The whole project is about this.

## Schedules

**Schedule.** The rule that decides which task to practise next.

**Look (feeler test).** Asking a task's questions without training, to see
whether it has slipped. It costs work.

**Slipped-task schedule.** Practise the newest task; every few steps look at
the old ones; go back only to one that has slipped.

## The walls

**Wall one.** Our name for a failure: the growth rule got stuck with exactly
one question wrong and a flat output, on about half of a random set of small
tasks. It fell in round three.

**Wall two.** The bracket tasks could not be mastered by plain training. They
need a per-connection step size and a large network.

## Rules, strategies, search

**Strategy (teaching strategy).** A complete recipe for teaching: how to
start, which operations to apply when, and what to practise.

**Formal language.** Our way of writing a strategy as plain data that a
program runs. See [[The formal language]].

**Interpreter.** The program that runs a strategy written in the formal
language.

**Global rule.** A rule that looks at the whole network or the whole task
(for example "the task's error has stalled").

**Local rule.** One small rule that looks only at one node or connection and
its neighbours, applied at every place in the network.

**Search (brute-force search).** Try tens of thousands of strategies drawn at
random and keep the best.

## Ways of showing values (representations)

**Representation.** How a task's values become numbers on input and output
nodes. Full list with results: [[Representations]].

## Connect Four

**Policy.** A trained network that chooses moves.

**Champion.** The best policy so far: `connect4-L5-pol-00190`.

**No search.** The policy looks at the board once and moves. This is the
score of record.

**Search, lookahead.** The policy tries moves in its head before choosing. A
"200-position search" examines up to 200 positions per move. The method is
Monte Carlo tree search as AlphaZero uses it: the move output suggests which
moves to try and the value output judges each position reached.

**Solver, ply.** A solver is a program that plays by looking ahead perfectly
for a set number of moves. One ply is one move by one player.

**Solver ladder.** The Connect Four yardstick: games against solvers that
look 1, 2, 3, 4, 5 and 6 moves ahead. The score runs from 0 to 1, and 1.0 is
not reachable. It has nothing to do with the task ladder.

**Standard openings, fresh openings.** The solver ladder starts games from 14 fixed
openings. The champion was selected on those, so it looks better on them than
it is. The 120 fresh openings were never used for selection.

**Cycle.** One round of training: 200 games of self-play, a training pass,
and scoring.

**Self-play.** The policy learns by playing against itself.

**PPO, A2C.** Two standard reinforcement-learning methods that learn moves
directly from game results, with no search.

## The swarm

**Agent.** One AI session given one area of work for about two and a half
hours. **Coordinator:** the session that assigns work, checks results, and
writes this wiki. **Round:** one batch of agents. **Message board, idea log,
handoff:** the shared files agents use to pass findings, untested ideas and
their closing notes.
