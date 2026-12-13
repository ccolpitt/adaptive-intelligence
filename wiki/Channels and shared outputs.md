# 20261213 Channels and shared outputs

*How information should enter and leave a network, so that one network with
a fixed set of inputs and outputs can learn an unbounded set of skills. This
is direction set by the project owner on 12 December 2026. Read it to see
why most experiments use one answer neuron per task and why that cannot be
the end, and what has been found about sharing one set of outputs. Brought
up to date on 13 December 2026, after round ten.*

Symbols are in [[Formal definitions]], terms in [[Glossary]], results in
[[Findings]]. A **network** is made of artificial neurons. An **input
neuron** holds a number we put in, an **output neuron** holds a number we
read as the answer, and a **hidden neuron** sits between them. A **skill** is
a family of related tasks, and a **task** is one exact job.

## The problem

Today every task gets its own answer neurons. One network that learned 16
tasks has 16 separate sets of outputs. That cannot scale. A person sings,
speaks English and German with one voice, and walks, runs and skips with one
pair of legs. A new skill does not come with a new limb.

The same is true on the input side. Sound always arrives at the ears. Touch
arrives through the skin. A new skill does not come with a new sense.

So the target is: **a fixed set of input channels and a fixed set of output
channels, shared by every skill.**

## Channels

A **channel** is a named, typed group of neurons through which one kind of
information passes.

| Property | Meaning | Example |
|---|---|---|
| Name | What it is | "symbols in", "picture in", "answer out" |
| Direction | Input or output | |
| Type | The kind of value | true-or-false, small whole number, grid of cells, picture, sound |
| Shape | How many neurons | 7 neurons; a 6 by 7 grid |
| Code | How values become numbers | +1 and -1; one neuron per value |

A task declares which channels it uses. Two tasks that use the same channel
share the same neurons. The channels in use at first were all **symbolic**:
the task hands the network clean symbols such as "true" or "5". Since round
four there are also **sensory channels**.

**Sensory channels** carry raw signals: a picture of a board, a sound. A
skill that works on symbols needs another skill in front of it that turns the
raw signal into symbols. Looking at a Connect Four board and seeing which
cells hold which pieces is one such skill.

We do not prescribe the list of channels. We start with the fewest that the
tasks need and add one when a task cannot be posed without it.

## How one set of outputs can serve many tasks: three proposals

**Proposal 1. Outputs by type, not by task.** There is one output channel per
*kind of answer*: one neuron for yes-or-no answers, a small group for a
number, seven neurons for a column to play. Every task whose answer is
yes-or-no uses the same neuron. The task is named in an input channel (an
instruction), and the network is **gated** by it, so the same output neuron
computes different things for different tasks. A **gate** is a connection
that multiplies a neuron's output instead of adding to it, so that a signal
can switch the neuron on (1), off (0) or upside down (-1); it is explained
with a worked example in [[Node vectors and steering]]. *This is the
proposal that was tested first, and it works (see the first results below).*

**Proposal 2. One small alphabet, used over time.** The network has a small,
fixed set of output actions and answers by producing a sequence of them, the
way speech is a sequence of a few dozen sounds and typing is a sequence of
keys. An unbounded set of answers comes from a bounded set of outputs. This
is how people and language models do it. It needs sequences, which need
connections with a delay. A first network that learned the small language of
arithmetic by reading one symbol at a time is in finding M1.

**Proposal 3. The skill chooses the outputs.** Each skill has an identifier
that says which output neurons carry its answer. This is easy and is close to
what most experiments do now, but it only moves the problem: someone must
assign the neurons, and people find more than one way to do a task with the
same body. *Kept as the fallback.* It also does not meet the rule of no
outside hands ([[Formal definitions]], section 0) if a table outside the
network looks up the task and picks the outputs.

The project owner raised a fourth point: different people complete the same
task in different ways. That argues for proposals 1 and 2, where the network
decides how to use its outputs, over proposal 3, where the designer does.

## First results (round four, 12 December 2026)

Proposal 1 was tested: one answer neuron shared by every task, with the task
named in an instruction. The table counts runs (trainings from different
random starts) out of ten that learned all 8 tasks with 4 hidden neurons.
More is better.

| How the network is told the task | Runs that learned all 8 tasks |
|---|---|
| The task multiplies each hidden neuron by a number from -1 to +1 | 10 of 10 |
| A separate answer neuron per task | 9 of 10 |
| The task as extra inputs | 4 of 10 |
| The task multiplies each hidden neuron by a number from 0 to 1 | 0 of 10 |

So shared outputs work, and they need the multiplier to be able to go
negative. At 16 tasks this cost 1.2 times the work of a separate answer
neuron per task (a ratio of two costs; below 1 would be good, so this is
slightly bad); the other ways cost 1.8 to 2.9 times (finding D5). This
shows that many tasks can sit on one set of neurons and one output. It does
not show that the sharing is cheaper than separate networks.

**Mastery of a skill, measured for the first time.** Mastery belongs to a
skill: it is the share of questions answered correctly on tasks of the skill
that were held back from training. When the instruction has structure (which
basic function, which inputs are negated), the network answered the held-back
tasks at 83% to 86% accuracy with no further training. Guessing the commonest
answer scores 35%, so this is good, though on average only 2.7 of the 6
held-back tasks had every question right. When each task only has a free
learned label, it answered 52%, which is chance (finding D6; finding D7). The
lesson: an instruction must describe the task in parts that other tasks
share. The network could not find such an instruction by itself, but a
written one reached 0.99 (finding J6).

Experiments `s001` to `s011`; full account in
`swarm/agents/shared-io/handoff.md`.

**The first sensory channel.** The Connect Four champion plays as well from a
picture of the board as from symbols (a Connect Four score of 0.705 either
way, higher is better), once a small reader has been trained on about 300
pictures (finding I1). A **reader** is a small network that turns a raw
signal into symbols. The reader breaks when the board is shifted by half a
cell: the share of whole boards read right fell from 99.9% to 48.5% (finding
I2). Learning to play straight from the picture needed thousands of pictures
and still played badly, which supports the two-step design: one skill turns
the picture into symbols, another works on the symbols. A reader that first
finds the board reads it anywhere (finding J9). Experiments `exp-070` to
`exp-074`.

## Naming the task

With shared inputs and outputs the network must be told, or must work out,
which task it is doing.

| Stage | How the task is known | Where it stands |
|---|---|---|
| Until round three | It is not. Each task has its own outputs and we read the ones we want | Still used in most experiments |
| Round four | An instruction channel carries a vector for the task, and that vector gates the network | Works when a person writes the instruction (findings D5, D6 and J6) |
| Later | The instruction is itself input in some channel (a written or spoken request), and turning it into a task vector is a learned skill | The network could not learn the instruction itself (findings D7 and J6) |
| Much later | No instruction. The network infers the task from the situation | Not started |

## Curricula by channel

Each channel needs its own first lessons, as the symbolic channel had copy,
not, and, or. These are filed as curricula, meaning ordered lists of tasks.
This is not the 16-task ladder ([[The ladder climb]]) and not the Connect
Four solver ladder.

**Seeing (pictures).**
1. Edges and contrast: is there a light-dark boundary in this patch?
2. Movement: did the patch shift between two frames?
3. Shapes: is there a disc in this cell?
4. A Connect Four board drawn as a picture, at different sizes, offsets and
   noise levels, turned into the symbolic board. Then the existing policy
   plays from what was seen. Started in round four (findings I1 and I2).
5. Written digits to numbers: the picture of a "1" means the number 1.
6. The same board seen from an angle.

Teaching easier seeing tasks first did not make the board cheaper to read,
on three tries (findings I3, J9 and K6). Counting from pictures joined the
number tasks with no new labels (finding K6).

**Hearing (sound).**
1. A loud sound in quiet: is there a sound?
2. One pitch, then telling pitches apart.
3. Telling sources apart: a voice, birds, then a voice with birds behind it.

A first ordered list of hearing tasks, learned from sound made by code, was learned
in round eight, and easier tasks first made a harder task quicker to learn for
the first time (finding M3).

**Putting channels together.**
A picture of a bird with birdsong is consistent. A picture of a bird with
the noise of a lorry is not. Tasks that reward noticing which pairs belong
together are how a model of the world begins to form across channels. A
meaning was partly shared across channels (finding K6), and a hard gate let
a network name shape-and-colour pairs it had never been shown (finding M5).

**Physics (symbolic at first).**
Newtonian mechanics as a list of tasks with exact answers: position from
speed and time; speed from acceleration; force, mass and acceleration;
energy; collisions; rotation. Open questions come before any experiment: how
mass, velocity and force are shown to the network, and how rates of change
(derivatives) are taught in a way that is both intuitive and exact. A first
step was a tiny physical world, where a network that predicted it let a
learner plan with about twenty times fewer attempts in the real world than
trial and error (finding N5).

## What we expect to see if this is right

As the same picture-reading neurons are used for boards and for digits, the
neuron vectors of the seeing region and of the number region should come to
overlap. The network's idea of "1" should be reachable from the symbol and
from the picture. That blending is the first sign of a shared model of the
world. Finding K6 saw a partial version of it.

## Modules (filed)

When networks are large, it may pay to define a small sub-network once and
copy it many times, as the cortex repeats columns of neurons. Two questions to
test when we get there: is a module only a shorthand for building the
network, or does it also restrict what may connect into and out of it? This is
not needed at the present scale.
