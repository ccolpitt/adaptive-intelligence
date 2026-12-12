# Channels and shared outputs

How information should enter and leave the network, so that one network with
a fixed set of inputs and outputs can learn an unbounded set of skills. This
is direction set by the person on 2026-12-12. Symbols: [[Formal definitions]].

## The problem

Today every task gets its own answer nodes. One network that learned 16
tasks has 16 separate sets of outputs. That cannot scale. A person sings,
speaks English and German with one voice, and walks, runs and skips with one
pair of legs. A new skill does not come with a new limb.

The same is true on the input side. Sound always arrives at the ears. Touch
arrives through the skin. A new skill does not come with a new sense.

So the target is: **a fixed set of input channels and a fixed set of output
channels, shared by every skill.**

## Channels

A **channel** is a named, typed group of nodes through which one kind of
information passes.

| Property | Meaning | Example |
|---|---|---|
| Name | What it is | "symbols in", "picture in", "answer out" |
| Direction | Input or output | |
| Type | The kind of value | true-or-false, small whole number, grid of cells, picture, sound |
| Shape | How many nodes | 7 nodes; a 6 by 7 grid |
| Code | How values become numbers | +1 and -1; one node per value |

A task declares which channels it uses. Two tasks that use the same channel
share the same nodes. The channels in use so far are all **symbolic**: the
task hands the network clean symbols such as "true" or "5".

**Sensory channels** carry raw signals: a picture of a board, a sound. A
skill that works on symbols needs another skill in front of it that turns the
raw signal into symbols. Looking at a Connect Four board and seeing which
cells hold which pieces is one such skill.

We do not prescribe the list of channels. We start with the fewest that the
tasks need and add one when a task cannot be posed without it.

## How one set of outputs can serve many tasks: three proposals

**Proposal 1. Outputs by type, not by task.** There is one output channel per
*kind of answer*: one node for yes-or-no answers, a small group for a number,
seven nodes for a column to play. Every task whose answer is yes-or-no uses
the same node. The task is named in an input channel (an instruction), and
the network is **steered** by it, so the same output node computes different
things for different tasks ([[Node vectors and steering]]).
*This is the proposal being tested first.*

**Proposal 2. One small alphabet, used over time.** The network has a small,
fixed set of output actions and answers by producing a sequence of them, the
way speech is a sequence of a few dozen sounds and typing is a sequence of
keys. An unbounded set of answers comes from a bounded set of outputs. This
is how people and language models do it. It needs sequences, which need
connections with a delay. *Filed until those exist.*

**Proposal 3. The skill chooses the outputs.** Each skill has an identifier
that says which output nodes carry its answer. This is easy and is close to
what we do now, but it only moves the problem: someone must assign the
nodes, and people find more than one way to do a task with the same body.
*Kept as the fallback.*

The person raised a fourth point: different people complete the same task in
different ways. That argues for proposals 1 and 2, where the network decides
how to use its outputs, over proposal 3, where the designer does.

## First results (round four, 2026-12-12)

Proposal 1 was tested: one answer node shared by every task, with the task
named in an instruction.

| How the network is told the task | Runs that learned all 8 tasks, with 4 hidden nodes |
|---|---|
| The task multiplies each hidden node by a number from -1 to +1 | 10 of 10 |
| A separate answer node per task | 9 of 10 |
| The task as extra inputs | 4 of 10 |
| The task multiplies each hidden node by a number from 0 to 1 | 0 of 10 |

So shared outputs work, and they need the multiplier to be able to go
negative. At 16 tasks this cost 1.2 times the work of a separate answer node
per task.

**Mastery of a skill, measured for the first time.** When the instruction
has structure (which basic function, which inputs are negated), the network
answered tasks it had never been trained on at 83% to 86% accuracy with no
further training. When each task only has a free learned label, it could
not: 52%, which is chance. The lesson: an instruction must describe the task
in parts that other tasks share.

Experiments `s001` to `s011`; full account in
`swarm/agents/shared-io/handoff.md`.

**The first sensory channel.** The Connect Four champion plays as well
from a picture of the board as from symbols (0.705 either way), once a
small reader has been trained on about 300 pictures. The reader breaks when
the board is shifted by half a cell. Learning to play straight from the
picture needed thousands of pictures and still played badly, which supports
the two-step design: one skill turns the picture into symbols, another
works on the symbols. Experiments `exp-070` to `exp-074`.

## Naming the task

With shared inputs and outputs the network must be told, or must work out,
which task it is doing.

| Stage | How the task is known |
|---|---|
| Until round three | It is not. Each task has its own outputs and we read the ones we want. |
| Round four | An instruction channel carries a vector for the task, and that vector steers the network. |
| Later | The instruction is itself input in some channel (a written or spoken request), and turning it into a task vector is a learned skill. |
| Much later | No instruction. The network infers the task from the situation. |

## Curricula by channel

Each channel needs its own first lessons, as the symbolic channel had copy,
not, and, or. These are filed as curricula. Only the first is being started
now.

**Seeing (pictures).**
1. Edges and contrast: is there a light-dark boundary in this patch?
2. Movement: did the patch shift between two frames?
3. Shapes: is there a disc in this cell?
4. A Connect Four board drawn as a picture, at different sizes, offsets and
   noise levels, turned into the symbolic board. Then the existing policy
   plays from what was seen. *Started in round four.*
5. Written digits to numbers: the picture of a "1" means the number 1.
6. The same board seen from an angle.

**Hearing (sound).**
1. A loud sound in quiet: is there a sound?
2. One pitch, then telling pitches apart.
3. Telling sources apart: a voice, birds, then a voice with birds behind it.

**Putting channels together.**
A picture of a bird with birdsong is consistent. A picture of a bird with
the noise of a lorry is not. Tasks that reward noticing which pairs belong
together are how a model of the world begins to form across channels.

**Physics (symbolic at first).**
Newtonian mechanics as a ladder of tasks with exact answers: position from
speed and time; speed from acceleration; force, mass and acceleration;
energy; collisions; rotation. Open questions come before any experiment: how
mass, velocity and force are shown to the network, and how rates of change
(derivatives) are taught in a way that is both intuitive and exact.

## What we expect to see if this is right

As the same picture-reading nodes are used for boards and for digits, the
node vectors of the seeing region and of the number region should come to
overlap. The network's idea of "1" should be reachable from the symbol and
from the picture. That blending is the first sign of a shared model of the
world.

## Modules (filed)

When networks are large, it may pay to define a small sub-network once and
copy it many times, as the cortex repeats columns of neurons. Two questions
to test when we get there: is a module only a shorthand for building the
network, or does it also restrict what may connect into and out of it? This
is not needed at the present scale.
