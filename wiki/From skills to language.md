# 20261213 From skills to language

*Design thinking by the coordinator (the AI session that briefs the agents
and repeats one main result of each), written on 13 December 2026 in answer
to the project owner's questions, and brought up to date the same day with
what the later experiments found. Read it to see how the project's idea of a
vector at each neuron relates to the vectors inside a language model, and
what has been tested. Most of it is hypothesis. Where something was
measured, the text says so and cites the finding in [[Findings]].*

Terms are in [[Glossary]]. A **network** is made of artificial neurons; a
**hidden neuron** sits between the inputs and the answer. A **token** is one
word piece that a language model reads, such as "dog" or "3". An
**embedding** is the list of numbers a language model keeps for a token.

The questions were:

1. A language model gives every token a vector (a list of numbers). This
   project proposes giving every neuron a vector. How do the two relate, and
   should they share one space?
2. Could language, with attention, grow out of what is being built here?
3. Is a stored vector per neuron better than just watching which neurons are
   active during a task?
4. Should the network be rewarded for firing sparsely?
5. How should the system come to want to learn, and to learn from what it
   senses?

## 1. Two kinds of vector, and how they are one table

**A token vector says what a symbol means.** In a language model each token
has a list of numbers, learned by gradient descent (the standard way of
changing weights to lower the loss) while the model predicts the next token.
Tokens used in similar ways end up with similar lists.

**A neuron vector says what a hidden neuron is for.** In this project the
vector of a hidden neuron has one number per task: how much that task relies
on the neuron. A neuron used only by arithmetic tasks has large numbers under
the arithmetic tasks and zeros elsewhere. Older pages call it a "node
vector"; the page [[Node vectors and steering]] gives the hypothesis.

These look like different things, and the project owner's instinct was that
they might need one shared space. The claim of this section is that they
already share one, because both are views of a single table.

Write the table with one row per hidden neuron and one column per thing the
network can be asked about. The numbers below are made up, to show the
layout.

| | task "add" | task "less" | token "dog" | token "3" |
|---|---|---|---|---|
| neuron 1 | 0.9 | 0.8 | 0.0 | 0.7 |
| neuron 2 | 0.0 | 0.0 | 0.9 | 0.0 |
| neuron 3 | 0.6 | 0.0 | 0.0 | 0.5 |

- **Read along a row** and you get a neuron vector: what this neuron is used
  for.
- **Read down a column** and you get a vector with one number per neuron:
  which neurons this task, or this token, sets going. For a token, that
  column is its embedding. In this project's own terms, a token is an input
  neuron, and its embedding is the list of weights on the connections
  leaving that input neuron. No new building block is needed for it.

So there is one space that matters for meaning: the space with one
coordinate per hidden neuron. Tokens, tasks, pictures and board positions
are all patterns of activity in it. The neuron vector is the same table read
the other way.

**The design hypothesis that follows.** Do not build a separate, designed
space for meanings. Keep one learned space (the hidden neurons' activity),
and treat the neuron vector as an index into it that can be computed when it
is needed. This respects the worry about the "bitter lesson" (the
observation that methods which let the machine find structure beat methods
in which people design it): nothing about the meanings is designed by hand.
Only the way of measuring them is.

**Where the two differ, and should stay different.**

| | Token vector | Neuron vector |
|---|---|---|
| Attached to | An input symbol | A hidden neuron |
| Used by | The network itself, on every question | The rules that grow and protect the network |
| Learned by | Gradient descent | Measurement: counting which tasks rely on the neuron |
| A neuron that helps with language | Has no single entry; it takes part in many tokens | Has a large entry under "predict the next token" |

The last row is the project owner's point, and it is right: at the level of
whole skills, a language neuron's vector says "I help with language", not "I
mean dog". The finer meaning, dog against blue, lives in the columns.

**A task instruction is a third view of the same space.** Round four showed
that a network told which task to do through a structured instruction (an
instruction built from parts that several tasks share) answered 83% to 86%
of the questions of tasks it had never been trained on, which is good
against 35% for always guessing the commonest answer ([[Findings]]: finding
D6). The instruction works by switching hidden neurons on, off or upside
down. So an instruction is also a pattern over hidden neurons. A sentence
such as "add these two numbers" is the same thing in a richer code. That is
the route by which language enters: **language is the most general
instruction channel.** Under the rule of no outside hands ([[Formal
definitions]], section 0), the switching must be done by connections from
neurons that carry the instruction, not by a person's table of settings.

**What was found later.** The part of the hypothesis that a vector stored at
every neuron helps growth and protection was tested three times and came out
against it (findings C9, J2 and K4). The vector as a record is accurate, but
acting on it did not do better than simpler measures. The part that symbols
and numbers share neurons held up: after four number tasks were learned as
numbers, the same four tasks as symbols needed 0 new hidden neurons, against
5.5 from nothing, and the symbol 3 set going the same hidden neurons as the
number 3 (similarity 0.64, against -0.09 for other digits). The vectors of
the digit symbols lined up in the order of the numbers where the task needs
order ("less": 0.97) and not where it does not ("equal": -0.05) (finding K2).

## 2. Could language and attention grow out of this?

**Every exact task is already a next-token problem.** Write the task "add"
as a stream of symbols: `2 + 3 =`. Predicting the next symbol, `5`, is the
task. The bracket tasks (tasks of working out sums with brackets) are
already sentences in a small formal language. So next-token prediction does
not have to be bolted on. It is the same tasks shown through a different
channel: one symbol at a time.

**What attention needs, and what is here.** An attention head does three
things. For each pair of items it multiplies two activities together to get
a score. It turns the scores for one item into shares that add up to one
(this is called softmax). It then passes each item's content along in
proportion to its share.

| Ingredient | State in this project |
|---|---|
| Multiplying one neuron's activity by another's | Present since network version 0.3: the gate (a connection that multiplies a neuron's output instead of adding to it) and, since round six, the product neuron ([[Findings]]: finding K5) |
| Several items present at once | Present in the bracket tasks; connections with a delay give sequences |
| Shares that add up to one across a group of neurons (softmax) | Present since round six as a softmax group (finding K5) |
| The same small circuit applied at every position | Missing. This is the "module" idea, filed earlier |
| Remembering earlier items' results instead of recomputing them (the key-value cache) | An evaluation shortcut, not a building block. The same idea as saving the outputs of frozen neurons (experiment `l004`; finding B7) |

**What was tried.** The task "pointer lookup" is this: the input is several
items and a pointer, and the answer is the item the pointer names. A plain
network learned it on 0.00 to 0.04 of the held-back questions at every size
tried, which is as bad as guessing, and a network with a softmax group
answered 0.97 to 1.00 of them (finding M2). A single growth rule, offered
four kinds of part and told nothing about the task, picked the right part on
the selection task and the calculator and the wrong one on a task where a
shortcut was available (finding N3). Attention over the recent symbols did
not let the network answer longer sums it had never been shown, but with a
few examples of longer sums it picked them up about three times better than
a network without attention (finding N1). So attention is no longer only
hypothetical here, and it has not yet been shown to arise by itself.

## 3. Is a stored neuron vector worth having?

**Measured on 13 December 2026** (finding J2). Script:
`growing_networks/work/coordinator/probe_vs_vector.py`, ten runs per row
(runs are trainings from different random starts), seeds 7000 to 7009. For
each task and each hidden neuron, five ways of saying "this neuron supports
this task" were compared with the ground truth: switch the neuron off and
count the questions that go wrong. The score is the chance that a neuron that
matters is ranked above one that does not. It is a share between 0 and 1. A
score of 0.5 is a coin toss and 1.0 is perfect, so higher is better.

| Method | What it costs | Score on 16 random tasks | Score on 32 tasks in three skills |
|---|---|---|---|
| Stored neuron vector (gathered during training) | One stored number per neuron per task | 0.939 | 0.931 |
| Gradient probe on the finished network | One forward and one backward pass per task | 0.945 | 0.964 |
| Watch which neurons are active | One forward pass | 0.601 | 0.509 |
| Activity times the neuron's connection to the answer | One forward pass | 0.807 | 0.903 |
| How well activity lines up with the right answers | One forward pass | 0.536 | 0.548 |

**What it means.**

- **Just watching which neurons are active does not work in these
  networks.** It is close to a coin toss. The reason is specific: every task
  here is asked on the same list of questions, and a tanh neuron (a neuron
  whose output is never exactly zero) is never silent, so every neuron is
  "active" for every task.
- **A cheap forward look that also uses the connection weights gets most of
  the way** (0.81 and 0.90).
- **Storing the vector buys nothing over recomputing it.** The gradient probe
  on the finished network is as good or better. The stored vector only saves
  the backward pass, and it costs stored numbers.
- So the neuron vector should be treated as something to compute when a rule
  needs it, not something every neuron carries. The one case for storing it
  is a task whose questions are no longer available.

**The case that was untested then has since been tested.** On a network
whose neurons can be exactly silent, watching which neurons fire does
identify a task's neurons (finding K4). In the Connect Four champion, which
has ReLU neurons, only 12.6% of its neurons fire on a given position
([[Connect Four]]).

## 4. Should sparse firing be rewarded?

**The worry is justified for the small networks.** They use tanh, so every
neuron fires on every question, and the whole network is paid for on every
question. That is the main reason one shared network used to cost 2.4 to 2.7
times the compute of separate networks (a learning compute ratio above 1,
which is bad; finding B7).

**A separate reward for sparsity is not needed, and would count the same
thing twice.** Work is already defined so that a neuron which does not fire
costs nothing. What is missing is the means:

1. **Neurons must be able to be exactly silent.** ReLU neurons and hard gates
   (gates that are exactly 0 or 1) give exact zeros. Both are in the shared
   network since version 0.3.
2. **Training must feel the cost.** The count of multiplications is not
   something a gradient can follow. A small penalty on the size of each
   neuron's activity is the standard stand-in.
3. **Ranking stays as it is**: the share of tasks learned first, then work,
   measured as multiplications actually done.

**The prediction was tested.** With ReLU neurons, a gate per task and a small
activity penalty, each task fires a small part of the network, tasks of one
skill fire overlapping parts, and compute falls below that of separate
networks. The first two halves came out partly true and the last did not.
Each task fired about 8% of the shared network's hidden neurons, and watching
which neurons fire identified a task's neurons, but compute stayed above
separate networks and the neurons a task uses did not group by skill
(finding K4). When a task could close 96% of the network's neurons before
anything was computed, the tasks did group by skill, but each task kept as
many neurons as it would need alone, so compute per question stayed at 1.2
times that of separate networks, which is bad (finding L5). That experiment
let a per-task setting close the neurons. Under the rule of no outside hands
such a setting must come from other neurons in the network, so the result is
being checked in round eleven by the agent `nohands`. The project owner's
conviction that the right regions emerge, so that answering is cheaper, is
unchanged; the finding is "not yet".

## 5. Wanting to learn, and learning from the senses

**Curiosity as a rule.** The proposal was a rule inside the formal language,
a *task chooser*, that reads how fast the loss on each available task is
falling and picks the task where it is falling fastest. A learned task has no
progress left. A task far too hard shows no progress either. What remains is
the task that is a little harder than the network can do now, which is what
was asked for. This is known in published work as choosing by learning
progress (cited from memory, not checked). It was tested: on the task ladder
(the 16 tasks of [[The ladder climb]]), a learner that chose its next task by
learning progress used 3.06 billion operations, and one that picked at random
among the tasks not yet learned used 3.10 billion, against 4.21 billion for
the fixed order (lower is better). Most of the saving came from skipping
tasks already learned, so curiosity as such did not find a better order
than that (finding K3).

**Frustration already exists.** The growth rule adds a neuron when the count
of wrong answers has not fallen for 100 steps. That stall signal is the
system finding that it lacks capacity. It can be named and reported as such.

**A world model is one more skill.** "Predict what comes next" (the next
picture, the next symbol, the next board) is a task like any other, with an
exact answer available for free. A network that has learned it has neurons
that stand for how the world changes, and a new skill can reuse them. That
is the mechanism by which a new skill would need less trial and error. This
was tested in a tiny physical world: a learner that plans inside the
network's own prediction needed about twenty times fewer attempts in the
real world than one that learns by trial and error (finding N5).

**Experiencing as well as naming.** The test is whether a meaning learned
through one channel shows up in another. The first experiment taught "three"
through the number channel (arithmetic), through a picture (three lines) and
as a token (`3`), and checked whether the three inputs set the same hidden
neurons going. A meaning was partly shared across channels, and counting from
pictures joined the number tasks with no new labels (finding K6).

**Task lists for the senses.** Each channel gets its own ordered list of tasks,
from trivial upward, and the lists are joined where they meet. These lists
are the proposal. A "task list" here is any ordered list of tasks. It is not
the task ladder of 16 tasks, and it is not the Connect Four solver ladder.

| Channel | Tasks, easiest first |
|---|---|
| Seeing | light or dark; high or low contrast; where an edge is and which way it runs; how many lines (1, 2, 3); which shape; which colour; shape and colour together; which shapes fit together; what moved between two pictures |
| Hearing | loud or soft; high or low; one source or several; fast or slow; a short tune repeated or changed |
| Symbols | the present task ladder ([[Tasks and skills]]) |
| Joins | count lines, then add the counts; read a board from a picture, then play; name a picture with a token |

Teaching the easier seeing tasks first did not make harder ones cheaper, on
three tries (findings I3, J9 and K6). On a first ordered list of hearing tasks,
learned from sound made by code, easier tasks first made a harder task
quicker to learn for the first time (finding M3).

## What was run, and what happened

| Experiment | The question it asked | What happened |
|---|---|---|
| Sparse firing | With ReLU, gates and an activity penalty, does each task fire a small part, and does compute fall below separate networks? | Each task fired about 8% of the neurons, compute did not fall (finding K4) |
| Watching on a sparse network | Does "which neurons fire" identify a task's neurons once neurons can be silent? | Yes (finding K4) |
| Tasks as symbol streams | Taught "add" as numbers and then as a stream of symbols, does the second reuse the first's neurons? Do the digit tokens' vectors line up in order? | Yes to both, where the task needs order (finding K2) |
| Pointer lookup | Does a network with a softmax group learn it, and does growth build such a circuit by itself? | The softmax network answered 0.97 to 1.00 of held-back questions (finding M2). Growth chose the right part on some tasks and not others (finding N3) |
| Task chooser | Does choosing by learning progress learn the task ladder with less work than a fixed order? | Yes, but mostly by skipping what is learned (finding K3) |
| One meaning, three channels | Do the number 3, three lines and the token `3` share neurons? | Partly (findings K2 and K6) |
