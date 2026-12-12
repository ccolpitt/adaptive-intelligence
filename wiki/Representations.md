# Representations

A network only has numbers on input nodes and numbers on output nodes.
Someone has to decide how "true", "5" or "red piece" becomes numbers. That
decision is the **representation**. There is no neutral choice: each one
builds in an assumption. This page lists every representation we used and
what each one did to the results. Terms: [[Glossary]].

**The short version: every time the representation was varied, the result
changed, often by a large factor. It is not a detail.**

## 1. Showing true and false

| Name | True | False | How the answer is read |
|---|---|---|---|
| Signed | +1 | -1 | The sign of the output |
| Zero-one | 1 | 0 | Whether the output is above one half |
| One line per value (dual rail) | (1, 0) on two nodes | (0, 1) | Which line is higher |

What it changed:

| Measurement | Signed (+1 / -1) | Zero-one (1 / 0) | Experiment |
|---|---|---|---|
| Hidden nodes needed for one task | the same | the same | `t001` |
| Steps to master "same", one hidden node | 24 | 319 (31 after tuning the step size) | `t001` |
| Hidden nodes for 32 five-input tasks, freeze-and-read | 19 | 30 | `gr023` |
| Speed of the wall-one fix | 1 | about 7 times slower | `gr020` |

**Why signed does better (theory).** With zero-one, a false input is the
number 0. A connection carrying 0 delivers nothing, and it also receives no
correction, because the correction for a connection is proportional to the
value it carries. So with zero-one the network learns nothing from the
"false" half of its inputs on those connections. With signed, false is -1 and
carries as much signal as true. A second reason: values centred on zero make
gradient descent better behaved, a known result in published work on training
networks.

**Take-away.** Use codes that are centred on zero, so that every value
carries signal. Allowing negative numbers is the simplest way to do that.

## 2. Showing a small whole number (0 to 7)

| Name | How 5 is shown | What it assumes |
|---|---|---|
| One node per value ("one-hot") | Eight nodes, only the sixth is on | Nothing: every number is just a different label |
| One node holding the size ("magnitude") | One node carrying 5 (scaled) | Numbers are ordered and evenly spaced |
| Binary digits | 1, 0, 1 on three nodes | Numbers are built from powers of two |
| Thermometer | The first five nodes of eight are on | Numbers are ordered |
| Learned codes | A few free numbers per value, adjusted by training | Nothing; the network chooses |

What it changed:

| Measurement | One node per value | Size node | Binary |
|---|---|---|---|
| "Equal" on numbers never taught, inside the taught range | no | **yes** (28 of 28 unseen questions on 8 of 10 seeds) | no |
| "Equal" beyond the taught range, with long training | no | **yes** (5 of 5 seeds) | no |
| Steps to finish "equal" on 0 to 7 after 0 to 5 is known (from nothing) | 160 (290) | **30** (320) | 85 (225) |
| Hidden nodes for the whole 16-rung ladder | **216** | 497 | 220 |
| Stones game, learned from wins and losses only | **5 of 5 seeds** | 0 of 5 | **5 of 5** |

Experiments: `t002`, `t004`, `t006`, `t010`, `t014`, `t015`.

**Reading.** The size node is the only code that carries the *idea* of a
number to numbers it was never taught, because nearby numbers look nearby.
But it makes "which operator, which brackets" hard to read, and it could not
learn the stones game from results alone, where the answer depends on the
remainder after dividing by three, which a single size does not show. One
node per value assumes nothing and carries nothing over, yet it built the
smallest ladder network. There is no single best code. The right one depends
on the task.

**Learned codes** (`t003`): when the network chooses its own code for each
number, the codes line up in order only when the task depends on order ("less
than"). For "equal" and "one more" they stay scrambled: the network just
memorises pairs.

## 3. Showing which task is being asked

| Name | How | Result |
|---|---|---|
| One output node per task | Each task has its own answer node; we read the one we want | Both tasks mastered on 60 of 60 runs (`l002`) |
| One shared output plus a task signal | An extra input says which task; one answer node for all | 45 of 60 runs, and a bigger network |
| A learned description per task | Four learned numbers per task as extra inputs | Similar tasks end up close together, but a new task cannot be picked up from it: 66% right against 80% for just teaching a fresh network (`l010` to `l014`) |

More on this choice, and what it means for telling "talking" from "playing
the piano": [[How a network is taught here]].

## 4. Showing a game board

| Name | How | Result |
|---|---|---|
| My pieces, their pieces | Two grids, from the point of view of the player to move | Tic-tac-toe at 0.98 on 3 of 3 seeds in about 40,000 games (`exp-050`) |
| Red pieces, yellow pieces, who just moved | Three grids, fixed colours | 0.98 on 1 of 3 seeds, in 186,000 games: about five times worse |

Connect Four itself has only ever been shown one way (two grids). Comparing
others is idea `i067`.

## 5. The error the network trains on

This is part of how a task is posed to the learner, so it is listed here.

| Name | What it does | Result |
|---|---|---|
| Squared error | The usual one. Its pull fades when an output is saturated. | Stuck on 6 of 12 random three-input tasks (wall one) |
| Error without the output's own slope | The pull does not fade when the output is confidently wrong. (This is the pull that the standard "cross-entropy" error gives.) | 120 of 120 runs mastered, no extra nodes (`gr020`) |

## What has not been varied yet

- The Connect Four board.
- How moves (actions) are shown, beyond one test in the stones game.
- Fractions.
- Most experiments still ran under a single representation. From round three
  on, every experiment must name its representation and run two where cheap.
