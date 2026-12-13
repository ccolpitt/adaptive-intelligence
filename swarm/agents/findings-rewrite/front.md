# 20261213 Findings

*Rewritten from start to end on 13 December 2026, at the project owner's
request. The page before the rewrite is kept at
`wiki/archive/Findings-20261213-before-rewrite.md`.*

## What this document is for

This is the record of what the project has found. It holds every result,
whether it went the way we hoped or not, so that anyone can see what is
known, how it was learned, and how far to trust it. It is the source for
any report we share.

Each finding is written to be read by itself. It says where the research
stood at the time, what we expected and why, what was done, what happened,
and what that changed. Every technical word is explained in the finding
where it is used, so you do not need the Glossary or the other findings to
follow one.

## How to read it

- **The findings are grouped into eleven parts by subject**, listed in the
  [index](#index) below. Inside a part they are in order of time, so a part
  can be read as a story.
- **Every finding has a number** such as A2 or K1. The letter says roughly
  when it was found: A to I in the first four rounds of experiments (12
  December 2026), then J, K, L, M and N for rounds five to nine (12 and 13
  December). The numbers are permanent, and other documents cite them.
  Links such as [finding K1](#k1) jump to the finding.
- **Every finding has the same blocks**: a small table saying when it was
  found, how it came out and how sure we are; then *Where the research
  stood*, *Hypothesis*, *Experiment*, *Result*, *So what*, and *Records*
  (experiment identifiers and file names, for looking things up).
- **"How sure" has three grades.** *Solid*: several experiments of ten or
  more runs each, and the result was repeated by someone other than the
  agent that found it. *Fair*: one well-run experiment, or several small
  ones that agree. *Thin*: few runs, or one agent's code only.
- **A run** is one training of a network from one random starting point.
  "10 of 10 runs" means the experiment was repeated ten times from ten
  different random starts and came out the same way every time.
- **An agent** is one AI session given one written question to investigate
  for about two and a half hours. **The coordinator** is the AI session
  that writes the agents' questions and, since round four, repeats one main
  result of every agent from random starts the agent did not use.

<a id="convictions"></a>
## What we hold to be true, and what we are only testing

The project owner asked that this document separate two kinds of
statement.

### Convictions

A conviction is something the project holds to be true and will not give
up because an experiment went against it. When an experiment goes against
a conviction, the finding is marked **"Not yet"**: this way of doing it
does not work yet. The finding must then say what was in the way, and
what to try next.

**Conviction 1. Skills that share neurons will be learned faster, and
with fewer neurons, than skills that each have their own network.**
Stated by the project owner on 13 December 2026: "if multiple skills can
share the same set of neurons, we will observe faster skill mastery with a
smaller number of neurons. I so foundationally believe this that we
should continue to poke."

**Conviction 2. A network that has learned related tasks learns the next
related task with less work than a network starting from nothing.** This
is the central hypothesis the project began with.

### Where the convictions stand on 13 December 2026

| Conviction | What the evidence shows so far | What is still in the way |
|---|---|---|
| 1, fewer neurons | Shown. One network holds 16 tasks with about a third of the stored numbers of 16 separate networks ([finding L4](#l4)); four tasks fit in three hidden neurons ([finding A2](#a2)) | Nothing on this half |
| 1, faster, counted in training steps | Shown for tasks that build on each other. On one shared network a later bracket task needs a fifth to a third of the steps it needs alone ([finding K1](#k1), [finding N4](#n4)) | Not shown for tasks that have little in common ([finding L6](#l6)) |
| 1, faster, counted in compute (the arithmetic actually done) | Shown against separate networks of a fixed, tuned size: 0.62 to 0.85 times ([finding L4](#l4), [finding M4](#m4)) | Not yet against the cheapest separate networks we know how to train, which start small and grow: the shared network costs 2.0 to 2.55 times as much ([finding N4](#n4)). Not yet for unrelated tasks ([finding L6](#l6), [finding M6](#m6)). The shared network has not yet been given the tricks that made the separate ones cheap |
| 2, between exact tasks | Shown. A task that can be read off what the network already has is learned about twenty times faster ([finding B1](#b1)); a reader for a new sense gets "which is more" for free from the number tasks ([finding K6](#k6), [finding M3](#m3)) | A new task that needs something the network does not have gets no help ([finding B2](#b2)) |
| 2, between games | A head start that fades, and no saving once the first game is counted ([finding B3](#b3), [finding B8](#b8), [finding J8](#j8)) | Too few runs and no exact scores so far. A proper test is running in round ten |

### Working hypotheses

A working hypothesis is something we test and will drop if the evidence
goes against it. The main ones so far, and where each stands:

| Working hypothesis | Where it stands |
|---|---|
| Freezing old weights is the way to keep old tasks | Depends on the tasks. Leaving weights open wins where a new task builds on old ones; protection wins where it does not ([finding A5](#a5), [finding M6](#m6), [finding M7](#m7)) |
| A vector stored at every neuron, saying what the neuron is for, will guide growth and protection | Against, three times. Watching which neurons are active is simpler and better ([finding C9](#c9), [finding J2](#j2), [finding K4](#k4)) |
| Easier tasks first makes harder tasks cheaper | Against in seeing, three times; a first small gain in hearing ([finding I3](#i3), [finding K6](#k6), [finding M3](#m3)) |
| A network can work out the structure of an instruction for itself | Against, three times; it needed a person to write the instruction ([finding D4](#d4), [finding D7](#d7), [finding J6](#j6)) |
| Making only a small part of the network active for each task will save work | Against so far: activity fell to 4% but each task kept its own neurons ([finding K4](#k4), [finding L5](#l5)) |
| The smallest network that fits also answers the most unseen questions | Supported where a rule is within reach of the kind of neuron used ([finding M2](#m2)) |
| The network can choose for itself what to reuse | Against so far, in three attempts ([finding M6](#m6), [finding N2](#n2), [finding N4](#n4)) |

## Words used in this document

Every finding explains its terms where it uses them. This table is here
so the meanings can be checked in one place.

| Word | Meaning |
|---|---|
| Network, neuron, hidden neuron | A network is made of neurons. A hidden neuron sits between the inputs and the answer. The size of a network is counted in hidden neurons. Older files say "node" for neuron |
| Weight | The number on a connection between two neurons. Training changes weights |
| Skill, task, question | A skill is a family of related tasks. A task is one member of the family. A question is one set of inputs with its right answer |
| Learned | A task is learned when the network answers every one of its questions correctly |
| Mastery | Belongs to a skill: the accuracy on tasks of that skill that were held back from training |
| Held back | Kept out of training and used only for testing |
| Run, seed | A run is one training from one random start. A seed is the number that fixes the random start |
| Compute | The multiplications and additions actually performed, in training and in tests |
| Memory | The number of stored numbers needed to keep the network |
| Work | Compute and memory together, weighted 60 to 40. A part of the network that is not active costs nothing |
| Separate networks | One small network per task. This is what a shared network is compared with |
| The ratio | The compute of one shared network divided by the compute of separate networks for the same tasks. Below 1 means the shared network was cheaper |
| The one-network milestone | Getting that ratio below 1 with every task still learned |
| Weights left open | While a new task is learned, any weight may change, including those that old tasks depend on |
| Lessons | Practice on old tasks while a new task is being learned. Older files say "mixed lessons" |
| Freezing | Locking the weights that lead into neurons old tasks depend on, so that learning a new task cannot change them |
| Growing | Adding a hidden neuron when learning has stopped improving |
| Activation function | The curve a neuron applies to the sum of its inputs. Three are used: tanh, ReLU and sigmoid |
| Gate | A switch on a neuron: its output is multiplied by a number set by something else, such as which task is being asked. A hard gate is exactly 0 or 1 (or -1) |
| Product neuron | A neuron that multiplies two sums of its inputs, where an ordinary neuron only adds |
| Softmax group | A group of neurons whose outputs are made to add up to one, so that they act as shares of attention |
| Nested tasks | Tasks where each one contains the one before it |
| Task ladder | Sixteen tasks, easiest first: copy, not, and, or, same, different, a three-term expression, equal, less, one more, add, a calculator task, and four bracket tasks |
| Bracket tasks | Four tasks of working out small sums with brackets, such as (2 - 1) x 2. Bracket task 1 has two numbers; 2 and 3 have three; 4 has four. They are nested |

