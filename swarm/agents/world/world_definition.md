# The ball world, written down as a channel and a task family

Written by `world`, round nine. This follows the style of `wiki/Formal definitions.md` and `wiki/Tasks and skills.md`. It is a proposal for the wiki; nothing outside `swarm/agents/world/` and `growing_networks/work/world/` was edited.

## The world

A ball sits on a line of 16 positions numbered 0 to 15. It has a whole-number velocity from -3 to +3 (positions moved per step of time). One step of time happens like this:

1. A push, one of -1, 0 or +1, is added to the velocity. The result is cut off at -3 and +3.
2. The ball moves by that new velocity.
3. If the move would take it past position 0 or position 15, it bounces: it lands as far inside the line as it would have gone outside, and its velocity changes sign.

A **state** is a pair (position, velocity): 112 states. A **question** is a state with a push: 336 questions. The answer to a question is the next state. Everything is a whole number and every answer is exact, so a network can be right on every question and we can count them.

## The channels

A channel is a named group of nodes with a type, a shape and a code (see `wiki/Channels and shared outputs.md`).

| Channel | Direction | Type | Shape | Code |
|---|---|---|---|---|
| ball position | in | whole number 0 to 15 | 15 nodes | ordered: node i is +1 when position is above i, otherwise -1 |
| ball velocity | in | whole number -3 to 3 | 6 nodes | ordered, as above |
| push | in | whole number -1 to 1 | 2 nodes | ordered, as above |
| next position | out | whole number 0 to 15 | 1 node | the node holds position divided by 3; read by rounding after multiplying by 3 |
| next velocity | out | whole number -3 to 3 | 1 node | the node holds the velocity; read by rounding |

Why these codes (`w001`): the ordered input code is the one that fits every time; one node holding the position as a plain number does not fit the bounce at all within 40 neurons. For the answer, one neuron per value cannot name an answer that no training question had (it was right on 8% of unseen states); an ordered or one-number answer can.

Showing velocity from the senses would mean two positions one step apart. That costs held-back accuracy (`w001`: 39% of held-back states right, against 64% when position and velocity are both given) and, after a bounce, the two positions no longer say what the velocity is (the ball has turned round, so the difference of positions is not the velocity), so the channel above gives velocity directly.

## The task family "ball world"

A **task** here is a rule set plus a kind of question. The rule set has four settings: the length of the line, the speed limit, whether the ends bounce, and the set of pushes. Every task in the family uses the same channels, so a network that has learned one is reading and writing the same nodes as for another.

| Rung | Task | Questions | What it asks |
|---|---|---|---|
| P1 | constant velocity | 100 (states whose move stays on the line) | where is the ball next (Newton's first law: no push, no change of velocity) |
| P2 | with bounce | 112 | the same, with the fold at the ends |
| P3 | with push | 336 | the same, with a push first |
| P4 | several steps ahead | the P3 network applied to its own answers, 1 to 8 steps | where is the ball after k pushes |
| C1 | reach and stop | 111 starts | choose pushes so that the ball is at a target position with velocity 0, in the fewest steps |
| C2 | reach with a velocity | 111 starts | be at the target with velocity +2 |
| C3 | avoid a position | 104 starts | reach the target and stop, never entering a forbidden position |
| C4 | a new target | 111 starts | reach and stop at a different position |

The control tasks (C) use the P3 world; they are about choosing, the prediction tasks (P) about knowing.

## The next three rungs toward force and mass

Each is chosen to be small and exact, and to ask one new question about how the numbers are shown.

1. **A constant pull (gravity), then a second direction.** Each step the velocity changes by one in a fixed direction before the push. The network gets no node for the pull: it is part of the world. Question: does the predictor learn a constant it is never shown, and does a network taught the old world and then the pulled world need fewer steps than one from nothing? Then add a second line at right angles (a 16 by 16 grid); the new question is whether two position codes and two velocity codes are learned as two copies of the same part.
2. **Force and mass as numbers.** A push becomes a force from -2 to +2 and the ball gets a mass of 1 or 2; the velocity changes by the force divided by the mass, rounded toward zero. Mass is first shown as an ordered number node, like position. Hold back some (force, mass) pairs: this is the first rung where a network must learn a division and answer pairs it was not shown. Newton's second law arrives as a task, not as a hint.
3. **Mass that is not shown.** The same world with the mass hidden. The network must tell the mass from how the ball answered earlier pushes, which means reading two or three steps of the past (a window of the last steps, the cheapest memory found in round eight) and deciding. This is the first rung where the state is not fully visible.

A fourth rung worth keeping in view: **two balls that collide** (equal and opposite pushes, Newton's third law), where the answer for one ball depends on the other.
