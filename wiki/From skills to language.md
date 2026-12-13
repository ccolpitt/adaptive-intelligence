# From skills to language

This page is design thinking, written by the coordinator on 2026-12-13 in
answer to the project owner's questions. Most of it is hypothesis. Where
something was measured, the page says so. Terms: [[Glossary]].

The questions were:

1. A language model gives every token a vector. This project gives every
   neuron a vector. How do the two relate, and should they share one space?
2. Could language, with attention, grow out of what is being built here?
3. Is a stored vector per neuron better than just watching which neurons
   are active during a task?
4. Should the network be rewarded for firing sparsely?
5. How should the system come to want to learn, and to learn from what it
   senses?

## 1. Two kinds of vector, and how they are one table

**A token vector says what a symbol means.** In a language model each token
has a list of numbers, learned by gradient descent while predicting the next
token. Tokens used in similar ways end up with similar lists.

**A node vector says what a neuron is for.** In this project the vector of a
hidden neuron has one number per task: how much that task relies on the
neuron. A neuron used only by arithmetic tasks has large numbers under the
arithmetic tasks and zeros elsewhere.

These look like different things, and the project owner's instinct was that
they might need one shared space. The claim of this page is that they
already share one, because both are views of a single table.

Write the table with one row per hidden neuron and one column per thing the
network can be asked about.

| | task "add" | task "less" | token "dog" | token "3" |
|---|---|---|---|---|
| neuron 1 | 0.9 | 0.8 | 0.0 | 0.7 |
| neuron 2 | 0.0 | 0.0 | 0.9 | 0.0 |
| neuron 3 | 0.6 | 0.0 | 0.0 | 0.5 |

- **Read along a row** and you get a node vector: what this neuron is used
  for.
- **Read down a column** and you get a vector with one number per neuron:
  which neurons this task, or this token, sets going. For a token, that
  column is its embedding. In this project's own terms, a token is an input
  neuron, and its embedding is the list of weights on the connections
  leaving that input neuron. No new building block is needed for it.

So there is one space that matters for meaning: the space with one
coordinate per hidden neuron. Tokens, tasks, pictures and board positions
are all patterns of activity in it. The node vector is the same table read
the other way.

**The design hypothesis that follows.** Do not build a separate, designed
space for meanings. Keep one learned space (the hidden neurons' activity),
and treat the node vector as an index into it that can be computed when it
is needed. This respects the worry about the bitter lesson: nothing about
the meanings is designed by hand. Only the way of measuring them is.

**Where the two differ, and should stay different.**

| | Token vector | Node vector |
|---|---|---|
| Attached to | An input symbol | A hidden neuron |
| Used by | The network itself, on every question | The rules that grow and protect the network |
| Learned by | Gradient descent | Measurement: counting which tasks rely on the neuron |
| A neuron that helps with language | Has no single entry; it takes part in many tokens | Has a large entry under "predict the next token" |

The last row is the project owner's point, and it is right: at the level of
whole skills, a language neuron's vector says "I help with language", not
"I mean dog". The finer meaning, dog against blue, lives in the columns.

**A task instruction is a third view of the same space.** Round four showed
that a network told which task to do through a structured instruction got 83
to 86% of questions right on tasks it had never been trained on (`s009`,
`s010`). The instruction works by switching hidden neurons on, off or
flipped. So an instruction is also a pattern over hidden neurons. A sentence
such as "add these two numbers" is the same thing in a richer code. That is
the route by which language enters: **language is the most general
instruction channel.**

## 2. Could language and attention grow out of this?

**Every exact task is already a next-token problem.** Write the task "add"
as a stream of symbols: `2 + 3 =`. Predicting the next symbol, `5`, is the
task. The bracket tasks are already sentences in a small formal language.
So next-token prediction does not have to be bolted on. It is the same tasks
shown through a different channel: one symbol at a time.

**What attention needs, and what is already here.** An attention head does
three things. For each pair of items it multiplies two activities together
to get a score. It turns the scores for one item into shares that add up to
one. It then passes each item's content along in proportion to its share.

| Ingredient | State in this project |
|---|---|
| Multiplying one neuron's activity by another's | Present since network 0.3: the gate |
| Several items present at once | Present in the bracket tasks; delays give sequences |
| Shares that add up to one across a group of neurons (softmax) | Missing. Activation functions act on one neuron at a time |
| The same small circuit applied at every position | Missing. This is the "module" idea, filed earlier |
| Remembering earlier items' results instead of recomputing them (the key-value cache) | An evaluation shortcut, not a building block. The same idea as caching frozen neurons (`l004`) |

So the answer to "could we?" is yes. A fixed attention head could be written
in the formal language after two additions: an activation function over a
group of neurons, and a way to reuse one circuit at many positions. It would
train by backpropagation like everything else. The open research question is
the more interesting one: whether a growth rule, scored on work, **chooses**
to build that circuit when given a task that needs it.

**The task that would show it.** "Pointer lookup": the input is several
items and a pointer, and the answer is the item the pointer names. A network
that can only add needs neurons for every item-and-pointer pair. A network
that can multiply needs far fewer. If growth under work minimisation reaches
the small circuit, attention has arisen.

## 3. Is a stored node vector worth having?

**Measured on 2026-12-13.** Script:
`growing_networks/work/coordinator/probe_vs_vector.py`, ten runs per row,
seeds 7000 to 7009. For each task and each hidden neuron, five ways of
saying "this neuron supports this task" were compared with the ground truth:
switch the neuron off and count the questions that go wrong. The score is
the chance that a neuron which matters is ranked above one which does not
(0.5 is a coin toss, 1.0 is perfect).

| Method | What it costs | 16 random tasks | 32 tasks in three skills |
|---|---|---|---|
| Stored node vector (gathered during training) | One stored number per neuron per task | 0.939 | 0.931 |
| Gradient probe on the finished network | One forward and one backward pass per task | 0.945 | 0.964 |
| Watch which neurons are active | One forward pass | 0.601 | 0.509 |
| Activity times the neuron's connection to the answer | One forward pass | 0.807 | 0.903 |
| How well activity lines up with the right answers | One forward pass | 0.536 | 0.548 |

**What it means.**

- **Just watching which neurons are active does not work in these
  networks.** It is close to a coin toss. The reason is specific: every task
  here is asked on the same list of questions, and a tanh neuron is never
  silent, so every neuron is "active" for every task.
- **A cheap forward look that also uses the connection weights gets most of
  the way** (0.81 and 0.90).
- **Storing the vector buys nothing over recomputing it.** The gradient
  probe on the finished network is as good or better. The stored vector only
  saves the backward pass, and it costs memory.
- So the node vector should be treated as something to compute when a rule
  needs it, not something every neuron carries. The one case for storing it
  is a task whose questions are no longer available.

**Not yet tested.** A network with ReLU neurons and shared outputs, where
the task arrives as an instruction. There neurons do fall silent, and
"which neurons fire" may work much better. In the Connect Four champion,
which has ReLU neurons, only 12.6% of units fire on a given position
([[Connect Four]]).

## 4. Should sparse firing be rewarded?

**The worry is justified for the small networks.** They use tanh, so every
neuron fires on every question, and the whole network is paid for on every
question. That is the main reason one shared network costs 2.4 to 2.7 times
the compute of separate networks (finding B7 in [[Findings]]).

**A separate reward for sparsity is not needed, and would count the same
thing twice.** Work is already defined so that a neuron which does not fire
costs nothing. What is missing is the means:

1. **Neurons must be able to be exactly silent.** ReLU neurons and hard
   gates give exact zeros. Both are in the shared network since version 0.3.
2. **Training must feel the cost.** The count of multiplications is not
   something a gradient can follow. A small penalty on the size of each
   neuron's activity is the standard stand-in.
3. **Ranking stays as it is**: accuracy first, then work, measured as
   multiplications actually done.

**The prediction to test.** With ReLU neurons, a gate per task, and a small
activity penalty, each task should fire a small part of the network, tasks
of one skill should fire overlapping parts, and compute should fall below
that of separate networks. That would be the emergent regions the project
owner asked for.

## 5. Wanting to learn, and learning from the senses

**Curiosity as a rule.** Today the coordinator's code chooses the next task.
The proposal is a rule inside the formal language, a *task chooser*, that
reads how fast the loss on each available task is falling and picks the task
where it is falling fastest. A mastered task has no progress left. A task
far too hard shows no progress either. What remains is the task that is a
little harder than the network can do now, which is what was asked for. This
is known in published work as choosing by learning progress (cited from
memory, not checked).

**Frustration already exists.** The growth rule adds a neuron when the count
of wrong answers has not fallen for 100 steps. That stall signal is the
system finding that it lacks capacity. It can be named and reported as such.

**A world model is one more skill.** "Predict what comes next" (the next
picture, the next symbol, the next board) is a task like any other, with an
exact answer available for free. A network that has learned it has neurons
that stand for how the world changes, and a new skill can reuse them. That
is the mechanism by which a new skill would need less trial and error.

**Experiencing as well as naming.** The test is whether a meaning learned
through one channel shows up in another. The first experiment: teach "three"
through the number channel (arithmetic), through a picture (three lines) and
as a token (`3`), and check whether the three inputs set the same hidden
neurons going. If they do, the token's meaning is grounded in the skill and
the picture, not only in other tokens.

**Ladders for the senses.** Each channel gets its own ordered list of tasks,
from trivial upward, and the lists are joined where they meet.

| Channel | Tasks, easiest first |
|---|---|
| Seeing | light or dark; high or low contrast; where an edge is and which way it runs; how many lines (1, 2, 3); which shape; which colour; shape and colour together; which shapes fit together; what moved between two pictures |
| Hearing | loud or soft; high or low; one source or several; fast or slow; a short tune repeated or changed |
| Symbols | the present task ladder ([[Tasks and skills]]) |
| Joins | count lines, then add the counts; read a board from a picture, then play; name a picture with a token |

## What to run, in order

| Experiment | Question |
|---|---|
| Sparse firing | With ReLU, gates and an activity penalty, does each task fire a small part, and does compute fall below separate networks? |
| Watching on a sparse network | Does "which neurons fire" identify a task's neurons once neurons can be silent? |
| Tasks as symbol streams | Taught "add" as numbers and then as a stream of symbols, does the second reuse the first's neurons? Do the digit tokens' vectors line up in order? |
| Pointer lookup | Does growth, scored on work, build a multiplying circuit? |
| Task chooser | Does choosing by learning progress master the ladder with less work than a fixed order? |
| One meaning, three channels | Do the number 3, three lines and the token `3` share neurons? |
