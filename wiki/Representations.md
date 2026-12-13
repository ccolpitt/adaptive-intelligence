# 20261213 Representations

*Every way a task has been shown to the network, and what each did to the
results. Read it to see why almost every experiment now has to say how its
values were turned into numbers. Brought up to date on 13 December 2026,
after round ten.*

A network only has numbers on its input neurons and numbers on its output
neurons. (A **network** is made of artificial neurons; an **input neuron**
holds a number we put in and an **output neuron** holds a number we read as
the answer.) Someone has to decide how "true", "5" or "red piece" becomes
numbers. That decision is the **representation**. There is no neutral
choice: each one builds in an assumption. Terms are in [[Glossary]] and the
findings are in [[Findings]].

**The short version: every time the representation was varied, the result
changed, often by a large factor. It is not a detail** ([[Findings]]:
finding D1).

## 1. Showing true and false

| Name | True | False | How the answer is read |
|---|---|---|---|
| Signed | +1 | -1 | The sign of the output |
| Zero-one | 1 | 0 | Whether the output is above one half |
| One line per value (dual rail) | (1, 0) on two neurons | (0, 1) | Which line is higher |

What it changed. A **hidden neuron** sits between the inputs and the answer;
a **step** is one pass over a task's questions followed by one adjustment of
the weights. For every row, fewer is better.

| Measurement | Signed (+1 / -1) | Zero-one (1 / 0) | Experiment |
|---|---|---|---|
| Hidden neurons needed for one task | the same | the same | `t001` |
| Steps to learn "same" with one hidden neuron | 24 | 319 (31 after tuning the step size) | `t001` |
| Hidden neurons for 32 five-input tasks, freeze-and-read (old neurons locked, new tasks allowed to read every neuron) | 19 | 30 | `gr023` |
| Time taken by the fix for "wall one" (a network stuck with one question wrong) | 1 (the reference) | about 7 times slower | `gr020` |

**Why signed does better (theory).** With zero-one, a false input is the
number 0. A connection carrying 0 delivers nothing, and it also receives no
correction, because the correction for a connection is proportional to the
value it carries. So with zero-one the network learns nothing from the
"false" half of its inputs on those connections. With signed, false is -1 and
carries as much signal as true. A second reason: values centred on zero make
gradient descent (the standard way of changing weights) better behaved, a
known result in published work on training networks. See finding D2 and
[[Theory notes]], note 2.

**Take-away.** Use codes that are centred on zero, so that every value
carries signal. Allowing negative numbers is the simplest way to do that.

## 2. Showing a small whole number (0 to 7)

| Name | How 5 is shown | What it assumes |
|---|---|---|
| One neuron per value ("one-hot") | Eight neurons, only the sixth is on | Nothing: every number is just a different label |
| One neuron holding the size ("magnitude") | One neuron carrying 5 (scaled) | Numbers are ordered and evenly spaced |
| Binary digits | 1, 0, 1 on three neurons | Numbers are built from powers of two |
| Thermometer | The first five neurons of eight are on | Numbers are ordered |
| Learned codes | A few free numbers per value, adjusted by training | Nothing; the network chooses |

What it changed. A run is one training from one random start.

| Measurement | One neuron per value | Size neuron | Binary |
|---|---|---|---|
| "Equal" on numbers never taught, inside the taught range | no | **yes** (all 28 held-back questions right on 8 of 10 runs) | no |
| "Equal" beyond the taught range, with long training | no | **yes** (5 of 5 runs) | no |
| Steps to finish "equal" on 0 to 7 after 0 to 5 is known (in brackets: from nothing); fewer is better | 160 (290) | **30** (320) | 85 (225) |
| Hidden neurons for the whole task ladder of 16 tasks; fewer is better | **216** | 497 | 220 |
| Stones game, learned from wins and losses only: runs that reached perfect play | **5 of 5** | 0 of 5 | **5 of 5** |

Experiments: `t002`, `t004`, `t006`, `t010`, `t014`, `t015`; finding D3.

**Reading.** The size neuron is the only code that carries the *idea* of a
number to numbers it was never taught, because nearby numbers look nearby.
But it makes "which operator, which brackets" hard to read, and it could not
learn the stones game from results alone, where the answer depends on the
remainder after dividing by three, which a single size does not show. One
neuron per value assumes nothing and carries nothing over, yet it built the
smallest network for the task ladder. There is no single best code. The right one depends
on the task.

**Learned codes** (`t003`): when the network chooses its own code for each
number, the codes line up in order only when the task depends on order ("less
than"). For "equal" and "one more" they stay scrambled: the network just
memorises pairs.

**Numbers written as symbols.** When the number tasks were shown as symbols,
one symbol at a time, the vectors of the digit symbols lined up in the order
of the numbers on "less" (0.97) and "add" (0.81), and did not on "equal"
(-0.05). So even a learned code takes on the order of the numbers only where
the task needs order (finding K2).

## 3. Showing which task is being asked

| Name | How | Result |
|---|---|---|
| One output neuron per task | Each task has its own answer neuron; we read the one we want | Both of two tasks were learned on 60 of 60 runs (`l002`) |
| One shared output plus a task signal | An extra input says which task; one answer neuron for all | 45 of 60 runs, and a bigger network |
| A learned description per task | Four learned numbers per task as extra inputs | Similar tasks end up close together, but a new task cannot be picked up from it: 66% of questions right against 80% for just teaching a fresh network (`l010` to `l014`) |
| A gate per task | The task multiplies each hidden neuron by a number from -1 to +1 | 10 of 10 runs learned all 8 tasks on one shared answer neuron (finding D5) |
| An instruction built from shared parts | A person writes the task as parts other tasks share | 83% to 86% of questions right on tasks never trained on (finding D6). Writing the offset of a number task as one signed number instead of six on-or-off neurons lifted the share right from 0.75 to 0.94 when the instruction was given as extra inputs (finding J6) |

More on this choice, and what it means for telling "talking" from "playing
the piano": [[How a network is taught here]] and
[[Channels and shared outputs]].

## 4. Showing a game board

| Name | How | Result |
|---|---|---|
| My pieces, their pieces | Two grids, from the point of view of the player to move | Tic-tac-toe reached a score of 0.98 (share of positions with a best move) on 3 of 3 runs in about 40,000 games (`exp-050`) |
| Red pieces, yellow pieces, who just moved | Three grids, fixed colours | 0.98 on 1 of 3 runs, in 186,000 games: about five times worse |
| A picture of the board | Pixels, read by a small reader that turns them into symbols | The Connect Four champion plays as well from the picture as from symbols once the reader has seen about 300 pictures, and the reader breaks when the board is shifted by half a cell (findings I1 and I2) |

Connect Four itself has been shown to the policy as two grids, and as a
picture through a reader.

## 5. The error the network trains on

This is part of how a task is posed to the learner, so it is listed here. The
**loss** is a number saying how wrong the network's outputs are.

| Name | What it does | Result |
|---|---|---|
| Squared error | The usual one. Its gradient (how hard a weight is pulled) fades when an output is saturated, meaning pinned near +1 or -1 | Stuck on 6 of 12 tasks of three inputs, never learning them ("wall one") |
| Cross-entropy: the loss without the output's own slope | The gradient does not fade when the output is confidently wrong. This is the loss recommended for yes-or-no answers | 120 of 120 runs learned, no extra neurons (`gr020`; finding C1) |

## What has not been varied yet

- How moves (actions) are shown, beyond one test in the stones game.
- Fractions.
- Most experiments still ran under a single representation. From round three
  on, every experiment must name its representation and run two where cheap.
