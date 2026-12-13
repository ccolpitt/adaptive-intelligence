# Findings

The findings of the project so far, stated at the level of "what we now
believe", each resting on a series of experiments. Positive and negative
findings are kept with equal care. This page is the source for any write-up.

**How to read an entry.** Each finding has: what we believe; what was done;
the evidence, with experiment ids that can be looked up in [[Experiments]];
how sure we are; and what limits it. Terms: [[Glossary]].

**How sure** is one of:
- **Solid**: several experiments, ten or more runs each, and re-run by the
  coordinator or by a second agent's independent code.
- **Fair**: one well-run experiment, or several small ones that agree.
- **Thin**: few runs, one agent's code only, or a single representation.

**Words.** A *skill* is a family of related tasks; a *task* is one member of
it; a *question* is one set of inputs. Nearly every finding below is about
tasks within one skill (true-or-false logic). Findings about different skills
are B3, B4 and section G. Experiment names keep their original wording.

All work so far was done on 2026-12-12, in three rounds, on tiny networks and
small games. Nothing here has been shown at large scale.

---

## A. Sharing nodes between tasks

### A1. Positive. When tasks share hidden nodes, the network grows far more slowly than the number of tasks.

**What was done.** One network was taught 8, 16 and 32 random five-input
tasks (32 questions each), under four ways of teaching, ten runs each.

**Evidence** (`gr023`). Hidden nodes at 8 / 16 / 32 tasks: each task given
its own nodes, 16 / 32 / 66; freeze old tasks and let new ones read every
node, 11 / 16 / 19; all tasks taught together, 6 / 8 / 9. Every task was
kept in every run. Going from 16 to 32 tasks added 34 nodes without sharing
and 3 with it.

**How sure.** Fair. One agent's code, ten runs, two representations.

**Limits.** The tasks were random, with no relationship between them. With
only 32 possible questions the curve must flatten eventually whatever the
rule.

### A2. Positive. A small network can hold more tasks than it has hidden nodes, and a rule exists that finds such a network.

**What was done.** Four chosen tasks were proven, by constructing the
network, to fit in three hidden nodes. Rules were then tested to see whether
they reach three.

**Evidence.** Freezing alone: never (0 of 20 runs, `gr009`, `gr012`). A
"rethink" before adding a node (re-teach all tasks so far together): three
nodes on 19 of 20 runs with all four tasks kept on 20 of 20 (`gr022`), and
in any order of the tasks (`gr017`). Teaching all four together from the
start: three nodes on 20 of 20.

**How sure.** Solid for the result. The coordinator re-ran `gr017`.

**Limits.** One set of four tasks. The network found has 36 connections; the
proven smallest has 31.

### A3. Negative. Sharing in sequence is still much more expensive than not sharing, and than learning everything together.

**Evidence.** The rethink costs 5.8 times the work of giving each task its
own node (`gr022`); in round two an earlier version cost up to 121 times
(`gr016`). Two of every three rethink attempts are wasted. For 32 tasks:
9 nodes and 36 million connection uses taught together, against 15 to 19
nodes and 125 to 380 million taught in sequence (`gr023`).

**How sure.** Fair.

**What it means.** The gap between "together" and "in sequence" is the price
of learning over time. Closing it is the central open problem.

### A4. Mixed. Freezing protects every old task, but it blocks tighter sharing.

**Evidence.** Freezing what old tasks depend on kept every task on 20 of 20
runs over five and six tasks (`gr008`, `gr013`), 32 tasks (`gr023`) and a
16-rung ladder (`t014`). But at a fixed network size it holds one task per
node and refuses the next (`gr009`); it lowered the best schedule's mastery
from 0.950 to 0.912 (`l016`); and in a game, a new game learned more slowly
on a frozen body than from nothing (`exp-052`).

**How sure.** Solid that it protects. Fair that it blocks.

**What it means.** Freeze-only cannot be the final rule when tasks are
unlimited and neurons are not.

### A5. Mixed. Open weights beat freezing when the network cannot grow, and lose when it can.

**What was done.** One network was taught 32 tasks one after another, with
old tasks either frozen or left open and reviewed. This was done twice: once
letting the network add hidden nodes as needed, and once with its size fixed
at what teaching all tasks together had needed.

**Evidence.** Allowed to grow, every arm kept all 32 tasks on 10 of 10 runs.
Freezing was cheapest; the best open arm cost 1.7 times its work and ended
with 15.5 hidden nodes against 21 (`ow001`). At a fixed size, freezing kept
all 32 on 0 of 10 runs (20.5 kept on average) because it ran out of room,
and open weights with mixed lessons kept all 32 on 10 of 10 runs at 0.88 of
freezing's work (`ow007`). The coordinator repeated the fixed-size test on
three new seeds: freezing kept 22, 25 and 21; open weights kept 32, 32 and
20.

**How sure.** Fair. One agent's code, five inputs, ten runs, and one of the
coordinator's three repeats did not agree.

**What it means.** A network with finite room facing an endless stream of
tasks is the fixed-size case. There, open weights with frequent tests and
lessons of the weakest old tasks is the better rule. Freezing is cheaper
only while the network may keep growing.

### A6. Positive. Old tasks move onto newer neurons only when everything is re-taught together.

**Evidence.** With all tasks re-taught together every 8 tasks, 84% of old
tasks came to depend on at least one node added after they were first
learned, and the network ended with 14 hidden nodes against 20. With review
or mixed lessons alone, almost none did (`ow004`).

**How sure.** Fair.

---

## B. Tasks helping each other (carry-over)

### B1. Positive. A new task that can be read off an existing node is learned about twenty times faster and needs no new node.

**Evidence.** 5 to 7 steps against 106 to 131 from nothing (`gr006`); 5.3
against 113.7 across six related pairs (`gr014`). On the ladder, "different"
after "same" took 11 steps against 207, and the first bracket rung after
"calc" took 153 against 2,816, both with no new node (`t014`). For numbers,
finishing "equal" on 0 to 7 after 0 to 5 took 30 steps against 320 (`t004`).

**How sure.** Solid on tiny tasks: three agents, different tasks.

**Limits.** Most of the saving is "the node is already there". About 100 of
the 113 steps from nothing are spent waiting before a node is added.

### B2. Negative. A new task that needs something the network does not have gets no help at all.

**Evidence.** 105 against 106 steps for unrelated pairs (`gr014`). On the
ladder, bracket rungs B2 to B4 took 0.8 to 1.1 times the steps they take
alone (`t014`, and `t009` in round two). At four inputs the search found
carry-over of about 0.02 (`s100`).

**How sure.** Fair.

**What it means.** Carry-over so far is reuse of a finished part. We have not
seen a task get easier because the network had learned something *general*.
A likely cause on the ladder: with one layer of hidden nodes, a new node
cannot be built on top of an old one ([[Theory notes]], note 3).

### B3. Positive, first of its kind. Carry-over happens between games.

**Evidence.** A network that had learned tic-tac-toe reached 0.95 on a
related falling-piece game in a median of 5,760 games, against 11,520 from
nothing; faster on 3 of 3 paired runs (`exp-052`).

**How sure.** Thin. Three runs, one agent's code, a simple learner.

**Limits.** The 60,000 games spent on tic-tac-toe are not counted. The step
up to Connect Four could not be measured: every run stayed at noise level
(`exp-053`).

### B5. Positive. On the ladder, later tasks really do run on neurons built for earlier ones.

**What was done.** The coordinator re-ran the ladder climb up to the first
bracket task and then cut each task's answer nodes off from the hidden nodes
that had been added for earlier tasks, to see what broke.

**Evidence.** With the earlier nodes cut off, the share of questions still
answered correctly fell from 100% to 0% for "add", to 2% for the calculator
task, and to 7% for the first bracket task (one node per value; three runs;
the other two number codes agree). "Add" arrived when the network already
had 6 hidden nodes and needed 1 more; alone it needs 3. Script:
`growing_networks/work/coordinator/reuse_check.py`.

**How sure.** Fair for the tasks checked. It is a check, not a registered
experiment, and it stops before the three large bracket tasks.

### B6. Positive. Letting hidden neurons read hidden neurons halves what the bracket tasks need.

**What was done.** In the ladder climb a new hidden node could only read the
inputs. The climb was re-run with a new hidden node allowed to read every
earlier hidden node.

**Evidence.** The three large bracket tasks together added 83 new hidden
nodes against 199, and the whole 16-task network ended at 99 hidden nodes
against 219. The third and fourth bracket tasks took fewer steps in the
climb than alone (7,326 and 7,219 against 8,285 and 8,972). All 16 tasks
stayed exactly right on 7 of 7 runs (`l005-read-all-earlier-nodes`).

**How sure.** Fair. Seven runs, one agent's code, not repeated by the
coordinator.

**Limit.** Compute did not fall (2.4 times separate networks against 2.6),
because every earlier node is still read at every step. Reading only the 12
most useful earlier nodes helped far less (`l003-how-many-sources`).

### B7. Mixed. The ladder still costs more than separate networks, but about half of the earlier figure was the way work was counted.

**Evidence.** Ratio of the climb's work to 16 separate networks: 5.6 under
round three's count; 3.7 counting only connections that carry a signal; 2.7
counting only the path of the task being asked. The climb uses 220 hidden
nodes against 322. There is no task on the ladder after which the climb
becomes cheaper in total (`l001-ladder-reuse-cost-deep`,
`l004-cache-frozen-nodes`).

**What it means.** The cost is each new task being connected to, and trained
against, every old node. Reuse itself is working: see B5.

### B8. Mixed. A small game first gives Connect Four an early head start that fades.

**What was done.** One network, with every weight shared between the two
games, was trained on three in a row on a 4 by 4 board and then on Connect
Four, with the search-trained recipe. Three such runs were compared with
three started from random weights.

**Evidence.** Connect Four games needed to reach 0.20 on the yardstick:
1,200, 600 and 1,200 with the small game first, against 1,600, 2,200 and
1,600 from random weights. By 2,400 games the runs from random weights were
level or ahead on all three. The small-game training cost about as much as
it saved (`exp-060`).

**How sure.** Fair. Three paired runs, a reduced search of 50 positions per
move, and runs capped at 2,400 games.

**What it means.** Carry-over between games is real early on, as B3 found
with a simpler learner, and it is not yet a saving. Connect Four training
also wore the small game down from about 0.93 to about 0.80. Training both
games in turns held it at 0.833 without slowing Connect Four (`exp-061`,
one run).

### B4. Negative. One network climbing a ladder of 16 tasks cost more than 16 separate networks.

**Evidence.** All 16 kept on 3 of 3 runs, with 216 hidden nodes against 301
for separate networks, but 5.6 to 6.5 times the work (`t014`).

**How sure.** Fair. Not yet scored by the protected scorer.

**What it means.** Holding many tasks is shown. Getting cheaper with each
task is not. See [[The ladder climb]].

---

## C. How the network learns

### C1. Positive. The "stuck with one question wrong" failure was caused by the choice of error, and the standard alternative removes it.

**Evidence.** With squared error, 55.8% of runs mastered a set of 12 small
tasks and 6 of the 12 were never mastered. With an error whose pull does not
fade when the output is confidently wrong: 120 of 120, with no added nodes
(`gr020`). Found a second way, independently, by the search (`s202`).

**How sure.** Solid. Re-run by the coordinator.

**What it means.** This is a known result that we had not applied. Use that
error by default.

### C2. Positive. Growing a network when learning stalls masters tasks that gradient descent alone cannot, and removing idle parts afterwards reaches the smallest known network.

**Evidence.** "Same" mastered on 10 of 10 runs by growth and 0 of 10 without
(`g000`). Lined-up new node: exactly one node on 100 of 100 runs (`gr005`).
Grow then remove: the proven smallest network on 180 of 180 runs (`gr007`).

**How sure.** Solid on true-or-false tasks of two and three inputs.

### C3. Negative. The growth rule did not work in a game.

**Evidence.** In tic-tac-toe, adding units when stalled ended at 0.90 to 0.94
against 0.98 to 0.99 for a network of fixed size (`exp-051`, `exp-054`). The
cause was not found.

**How sure.** Thin.

### C4. Positive, with a warning. Small tasks can be learned with no error passed backwards.

**What was done.** Each new hidden node was chosen as the best of 32 random
ones and never trained; only the output's connections were adjusted.

**Evidence.** 0.989 of tasks mastered on unseen three-input sequences and
0.992 on four-input ones, at less work than any gradient strategy (6,240
connection uses against 8,510) (`s200`).

**How sure.** Thin. It exists only in the search agent's fast engine and has
not been reproduced by other code.

**Warning.** Theory says choosing random nodes should stop working as inputs
grow ([[Theory notes]], note 4). Untested on brackets or games.

### C5. Positive. One small rule applied at every node kept working when the network doubled in size.

**Evidence.** A per-node rule found on networks of at most 8 hidden nodes
mastered 0.992 of 12 four-input tasks on networks of up to 16, against 0.817
for the best whole-network rule; 0.950 against 0.800 on five-input tasks
(`s201`).

**How sure.** Thin. Small held-back sets; part of the lead may come from a
second difference between the two rules.

### C6. Negative. Expressions with brackets are far harder than everything below them.

**Evidence.** Plain training never masters them. A per-connection step size
masters all 486 questions with 128 hidden nodes on 5 of 5 runs (`t007`,
confirmed by a second agent and the protected scorer in `l017`). The smallest
size is unknown.

**How sure.** Solid.

### C9. Negative so far. A vector at every node, in its simplest form, did not improve growth or protection.

**What was done.** Each hidden node kept one number per task: a running
average of how much it contributed while that task was trained. Three uses
were tested on 32 tasks: wiring a new node to related nodes, protecting
nodes in proportion to how much other tasks lean on them, and switching
nodes on and off by their vector.

**Evidence.** The record itself is accurate: it agrees with the expensive
test of switching a node off (rank agreement 0.84 to 0.92, `v001`). But
wiring by vector needed no fewer nodes than wiring blindly (`v002`).
Protection by vector kept up to 30 of 32 tasks where freezing kept 32, with
no fewer nodes (`v003`; repeated by the coordinator on three fresh seeds:
28, 30 and 31 against 32). Nodes specialised by skill only slightly above
chance (`v006`). Gates kept at most 18.5 of 32 tasks (`v005`).

**How sure.** Fair that the simple form does not help. Thin as a verdict on
the idea, because no task was ever reviewed, the vectors were plain lists
and not learned, and protection was per node.

**Worth noticing.** With nothing protected the network used 5 or 6 hidden
nodes where freezing used 13 to 17, and still averaged 0.87 to 0.90
accuracy across all 32 tasks. Open weights lose a few questions on many
tasks, not whole tasks.

### C7. Positive. The formal language can express the standard optimisers exactly.

**What was done.** Gradient descent, momentum, RMSProp, Adam, AdamW and sign
descent were each written as a rule in the formal language and compared with
PyTorch's own versions on the same small network and data.

**Evidence.** After 100 steps the weights differ by less than $10^{-14}$,
which is rounding (`l020`, ten runs each). The coordinator repeated it on
three fresh seeds with the same result.

**How sure.** Solid. Two independent runs against an outside reference.

**What it means.** Any way of changing weights that people use today can be
written in our system and compared fairly with the new rules we invent.

### C8. Positive. One connection with a delay is enough for a first memory task.

**Evidence.** "Is this input the same as the one before?" was learned on 10
of 10 runs with one delayed connection, and on none without it, where the
best possible is half right (`l022`). A larger first design learned it on 4
of 10 runs (`l021`).

**How sure.** Fair. One task, one agent's code, in an extension of the
network.

---

## D. How the task is shown (representation)

### D1. Positive. Representation changed the result every time it was varied, often several-fold.

**Evidence.** See the tables in [[Representations]]: 19 against 30 hidden
nodes for 32 tasks (`gr023`); 7 times in the speed of the wall fix
(`gr020`); 5 times in the games needed for tic-tac-toe (`exp-050`); 5 of 5
runs against 0 of 5 on the stones game (`t015`).

**How sure.** Solid as a pattern across four agents.

### D2. Positive. Codes centred on zero (+1 and -1) beat 1 and 0.

**Evidence.** As above, and `t001`.

**How sure.** Fair. The reason is understood ([[Theory notes]], note 2).

### D3. Mixed. No single way of showing numbers is best.

**Evidence.** One node holding the size is the only code that carried "equal"
to numbers never taught (`t004`, `t010`), yet it built the largest ladder
network (497 against 216 hidden nodes, `t014`) and could not learn the stones
game from results alone (`t015`).

**How sure.** Fair.

### D4. Negative. A learned description of a task did not let the network pick up a new task.

**Evidence.** Similar tasks ended close together (2.2 answers apart against
4.1 for random pairs), but finding a new task's description from half its
answers gave 66% right against 80% for teaching a fresh network (`l010` to
`l014`). A shared output with a task signal also lost to one output per task,
45 of 60 against 60 of 60 (`l002`).

**How sure.** Fair.

### D5. Positive. One set of outputs can serve many tasks, if the task can flip the sign of a hidden node.

**What was done.** Networks were given a single answer node shared by every
task, and four ways of being told which task is meant.

**Evidence.** Eight logic tasks, four hidden nodes, ten runs: all eight
learned on 10 of 10 runs when the task multiplies each hidden node by a
number from -1 to +1; 9 of 10 with a separate answer node per task; 4 of 10
with the task as extra inputs; 0 of 10 when the multiplier is limited to 0
to 1 (`s001`). The coordinator repeated it on ten new runs: 10, 8, 4 and 0.
At 16 tasks the cost was 1.2 times that of separate answer nodes. Two skills
shared one yes-or-no node, and six number tasks shared one number output
(`s004`, `s006`).

**How sure.** Solid for small logic tasks. Each task has only 4 or 8
questions, so this says little yet about larger tasks.

### D6. Positive, first of its kind. A network answered tasks it was never trained on.

**What was done.** Each task was described by a structured instruction:
which basic function, and which inputs are negated. Some combinations were
held back entirely.

**Evidence.** With 26 of 32 combinations trained, the 6 held-back ones were
answered at 83% to 86% accuracy with no further training. Guessing the
commonest answer scores 35%; copying the nearest trained task scores 62%.
Accuracy rose with the number trained: 65%, 80%, 82%, 86% (`s009`, `s010`).

**How sure.** Fair. One skill, one agent's code, ten runs.

**Limits.** Not complete mastery: on average 2.7 of the 6 held-back tasks
were answered fully right.

### D7. Negative. A free label per task carries nothing to a new task.

**Evidence.** With an unstructured learned label per task, a held-back task
could not be picked up from half its questions: 52% on the rest, against 61%
for guessing the commonest answer (`s002`). This agrees with round two
(`l011`).

**What it means.** For skill to carry over to a new task, the description
of the task must be built from parts that other tasks share.

---

## E. What to practise, and what it costs

### E1. Positive. Going back only to a task that has slipped matches practising everything, at about a fifth of the work.

**Evidence.** Six tasks: 0.950 mastered for 178,000 connection uses, against
0.950 for 896,000 when everything is practised every step, and 0.617 for
never going back (`l016`; earlier `l007`, `l013`, `l015`).

**How sure.** Solid for these tasks: 40 paired sequences, tests paid for.

### E2. Positive. Testing is not free, and should be done rarely.

**Evidence.** Counting tests raises the work 1.5 times when looking every 5
steps and 3.2 times when looking every step. Looking every step buys 2 points
of mastery for twice the work (`l016`).

### E3. Positive. Scoring on work alone already favours reuse.

**Evidence.** With mastery ranked first and work second, 78% of the best
strategies let a new task read old nodes, against 50% of random ones. Adding
a reward per shared node gave about 15% more sharing at the same mastery
(`s200`).

**How sure.** Fair.

---

## F. Search as a way of finding rules

### F1. Positive. A blind search over strategies found rules that work on tasks it never saw, and rediscovered the hand-written ideas.

**Evidence.** Rules found on two-input tasks held on three-input ones: 65%
against 44% for the first hand-written rule (`s000`). With carry-over in the
score, 98% of winners let new tasks read old nodes and 98% used a lined-up
node (`s100`).

**How sure.** Fair.

### F2. Negative. Search has tied the best hand-written rule, not beaten it.

**Evidence.** 81% against 82% on unseen three-input sequences; 76% against
85% on four-input ones (`s100`).

### F3. Negative, about method. A search finds whatever the score rewards, and a ranking made on one run is mostly luck.

**Evidence.** Scored without carry-over, every winner kept tasks apart
(`s000`). Scored on a single sum, the top strategy gave up mastery for
smallness (`s100`). Agreement between a one-run ranking and a four-run
ranking was 0.15; after fixing the ranking it was 0.72 (`s200`).

---

## G. Connect Four

### G1. Negative. The best policy is weaker than its headline number.

**Evidence.** 0.705 on the 14 standard openings, which reproduces exactly but
was the best of 220 tries; 0.600 on 120 openings it was never selected on
(`exp-029` verdict, and the fresh-openings yardstick). It keeps the game's
true result in 0.749 of the positions where moves differ; a random player
keeps 0.32.

A person played it three times (with 200 positions of thinking, with 2, and
with none) and lost all three.

**How sure.** Solid.

### G2. Positive. Thinking helps, and training can be made several times faster.

**Evidence.** With a correct search: 0.759, 0.815 and 0.833 at 50, 200 and
800 positions per move (`exp-030` search budget). A training cycle is 2.6
times faster with results identical to the last digit, and about twice as
fast again with three games played at a time (`exp-031`, `exp-035`).

### G3. Positive. A network now goes from random weights to about the champion's level in roughly ten hours.

**What was done.** Two networks were started from random weights with the
faster training loop and left to run.

**Evidence.** After 9.8 hours and 21,600 games, the run with the champion's
own network design averaged 0.618 over its last three cycles (best 0.673).
After 9.5 hours and 34,600 games, the run with outputs that keep the board's
shape averaged 0.661 (best 0.696). The champion's own run averaged 0.620
over its last 60 cycles (`exp-035`, `exp-036`).

**How sure.** Fair. One run of each kind.

**On a fair test they match the champion.** On the 120 fresh openings with
no search the two networks score 0.610 and 0.609, against the champion's
0.600. They keep the true result in 72.0% and 72.7% of the positions where
the move matters, against 74.9%.

**A correction.** An earlier version of this page said mastery was "days
away". That was a guess from the first 5,000 games and it was wrong about
reaching the champion's level. How long *near-perfect* play would take is
still unknown.

### G4. Mixed. PPO, which uses no search, was slow to start and then caught up.

**What was done.** PPO learns moves directly from wins and losses. It was
compared with the search-trained recipe at equal processor time.

**Evidence.** After one core-hour: PPO 0.101 and 0.042, search-trained 0.114.
After four core-hours: PPO 0.408 and 0.315, search-trained 0.280 (mean of
three runs). PPO played about 90,000 games an hour. Its first setup, and
A2C, collapsed onto a single opening. Starting the search-trained recipe
from PPO's half-hour weights gave no head start. Reward shaping moved
nothing in half an hour (`exp-040` to `exp-042`).

**How sure.** Thin. Two runs of one setup, and the two methods were timed
differently (processor time against clock time on a busy machine).

**A correction.** An earlier version of this page filed this as "did not
help", from the one-hour numbers alone.

### G5. Negative. Three smaller ideas did not pay off.

Random opening moves in self-play: +0.031 against a bar of +0.06,
inconclusive (`exp-030-random-openings`). Outputs that keep the board's
shape: +0.006, no gain (`exp-036`). Plain training in games forgets a great
deal: tic-tac-toe fell from 0.97 to 0.85 after the next game (`exp-052`).

---

## I. Seeing

### I1. Positive. The Connect Four policy plays as well from a picture of the board as from symbols.

**What was done.** Positions were drawn as small pictures. A reader of 7,891
weights was trained to turn a picture into the symbolic board, and the
unchanged champion played from what the reader saw.

**Evidence.** After 300 training pictures the reader gets 100% of whole
boards right on 2,000 positions it never saw, and the champion scores 0.705
behind it, the same as from symbols. With 30 pictures: 98% of boards and a
score of 0.665 (`exp-071`).

**How sure.** Fair. Three runs; not repeated by the coordinator.

### I2. Negative. The reader breaks when the board moves by half a cell, and learning to play straight from pictures is far worse.

**Evidence.** A shift of 3 pixels or more, cells of 4 pixels, or strong
changes of brightness, contrast or noise make it fail (`exp-072`). A new
body trained to copy the champion's moves directly from pictures scored
0.202 with 10,000 pictures (`exp-073`).

### I3. Negative so far. Teaching edges and discs first did not make the board cheaper to read.

**Evidence.** 77% of boards right against 84% from nothing, at 10 pictures
(`exp-074`). The two small tasks were themselves only learned to 93% and
96%, so the idea has not had a fair test.

---

## H. Findings about how we work

### H1. Positive. Writing a rule in the formal language catches mistakes.

Rewriting one agent's rules as data exposed an ordering slip that accounted
for about 84% of the "damage from plain training" reported in round one
(`gr011`). Running schedules inside the interpreter exposed a fault in the
language itself (`l018`, fixed in `l019`).

### H2. Negative. Several early headline numbers were overstated and had to be corrected.

Plain training forgets less than first reported (`gr011`). The schedule's
cost left out its tests (`l016`). The Connect Four champion's score was a
selected maximum. Each was caught by a later experiment, which is the system
working, but a reader of an early report would have been misled.

### H3. Negative. Much of the evidence is still thin.

Many results rest on three to ten runs, one representation, and one agent's
code. The entries above say which.

## J. Round five (in progress, 2026-12-13)

### J1. Positive. The round-four pieces are now in one shared network, and the round-four results reproduce on it.

**What was done.** The agent `core` rebuilt the shared network
(`growing_networks/core/network.py`, version 0.3) so that it has an
activation function per neuron, connections with a delay, the gate, the
cross-entropy loss and counts of compute and memory. It then repeated three
round-four results on it, each registered beforehand with the old number as
the prediction.

**Evidence.**

| Result | Round four | On the shared network | Coordinator's rerun on other seeds |
|---|---|---|---|
| Six optimisers against PyTorch (`c001`) | agree to 9.1e-15 | agree to 1.0e-14 | not rerun |
| Shared output, eight tasks, gate from -1 to +1 (`c002b`) | 10 of 10 | 10 of 10 | 10 of 10 |
| The same with a gate from 0 to 1 | 0 of 10 | 0 of 10 | 0 of 10 |
| The same with the task added as inputs | 4 of 10 | 4 of 10 | 2 of 10 |
| One delayed connection learns "same as the one before" (`c003`) | 10 of 10 | 9 of 10 | not rerun |

All 162 tests pass when the coordinator runs them. The backward pass is 2.8
to 5.8 times faster on wide networks.

**How sure.** High for the gate and the optimisers. The gate result has now
been obtained by two agents' code and three sets of seeds.

### J2. Negative for the stored node vector. Recomputing it when needed is as good, and just watching which neurons are active does not work in these networks.

**What was done.** For each task and each hidden neuron, five ways of saying
"this neuron supports this task" were compared with switching the neuron off
and counting the questions that go wrong. Script:
`growing_networks/work/coordinator/probe_vs_vector.py`, ten runs.

**Evidence.** The score is the chance that a neuron which matters is ranked
above one which does not. Stored node vector: 0.939 and 0.931 on two sets of
tasks. Gradient probe on the finished network: 0.945 and 0.964. Watching
which neurons are active: 0.601 and 0.509, close to a coin toss. Activity
times the connection to the answer: 0.807 and 0.903.

**What it means.** The vector is a measurement to make when a rule needs
it, not something each neuron must store. Watching activity fails here
because every task is asked on the same questions and tanh neurons are never
silent. It has not been tried on a network whose neurons can be silent. Full
table and reasoning: [[From skills to language]].

**How sure.** Fair. Ten runs, coordinator's script on the `vectors` agent's
network code, tanh networks with separate outputs only.

### J3. Positive. The Connect Four champion fires sparsely, and it is much bigger than it needs to be.

**Evidence.** On 7,459 positions from 300 games, 12.6% of the champion's
8,320 units fire on a given position, and 879 never fire. A network with
81,885 weights (the `head` run) reaches the same strength as the champion's
764,872. Without retraining, half of the weights in the two big layers can
be zeroed with the move changing in 2.3% of positions. Script:
`swarm/agents/coordinator/c4_firing.py`. Details: [[Connect Four]].

**What it means for the small networks.** ReLU neurons go silent without
being asked to. The small networks use tanh, where no neuron is ever silent,
so the work measure cannot reward a task for using only part of the network.

**How sure.** High for the firing counts. The pruning figures are without
retraining and measure whether the move changes, not playing strength.

### J4. Mixed. One shared answer neuron, taught one task after another, keeps every task, but it costs far more compute than separate networks.

**What was done.** The agent `combine` put the round-four pieces into one
learner: one answer neuron shared by every task, a gate from -1 to +1 set by
the task, weights left open, and mixed lessons (the new task plus the two
weakest old ones). The size was fixed at what teaching all tasks together
needs. Tasks were truth tables on five true-or-false inputs, either random
or "related" (each built from earlier ones by one logic step). Ten runs per
setting, five registered experiments (`cmb001` to `cmb005`).

**Evidence.**

| Question | Result |
|---|---|
| Does it keep every task? | Yes: all tasks on 10 of 10 runs at 16 and 32 tasks, random and related. Coordinator's rerun on five other seeds: all 32 kept on 5 of 5 |
| Without mixed lessons | 1 task of 32 kept (median). Coordinator's rerun: 1 of 32 on 5 of 5 |
| With freezing instead of mixed lessons | 20 of 32 kept (random), 23.5 (related) |
| Memory at 32 tasks, against 32 separate networks | 954 stored numbers against 2,477 (random); 600 against 1,385 (related) |
| Training compute at 32 tasks, against separate networks | about 40 times (random), 27 times (related) |
| The same with 1.5 times the minimum size | about 10 times (random), 17 times (related), and all 32 kept on 20 of 20 runs |
| Compute to answer one question later | 91 operations against 23 (random); 47 against 12 (related) |
| Growing only after 300 steps of failed lessons | all tasks kept up to 64, with 33 hidden neurons against 51 for growing at the first stall |

**What it means.** Keeping every task on one shared answer neuron is now
solid. The one-network milestone is not reached, and this setting is far
from it: the network stores 0.4 times the numbers but spends 10 to 40 times
the compute. Two reasons. Mixed lessons re-teach old tasks at every step.
And these tasks are tiny, so a separate network for each is already almost
free. A penalty on gates did not make firing sparser, and each task used
most of the neurons (21.3 of 27 on random tasks).

**How sure.** High that tasks are kept. Fair for the compute figures: they
rest on the agent's own count, on very small tasks, and on hidden neurons
that read only the inputs.

### J5. Negative. A gate set by the operators did not make the calculator and bracket tasks cheaper.

**What was done.** The agent `brackets` asked whether a multiplying
connection helps on tasks that look as if they need one: the calculator task
("a, an operator, b") and the bracket tasks B1 to B3. In the gated network,
the operator inputs set a number from -1 to +1 that multiplies a hidden
neuron. For each task it found the smallest number of hidden neurons at
which at least 8 of 10 runs learn every question (`b001`). The network had
two hidden layers of tanh neurons, cross-entropy and Adam.

**Evidence.** Smallest size that works, with the connections used to answer
one question in brackets.

| Task (questions) | Adding only | With the gate |
|---|---|---|
| Calculator (48) | 10 neurons (288) | 10 (338) |
| B1, two terms (27) | 6 (214) | 6 (244) |
| B2, three terms (243) | 16 (684) | 20 (1,032) |
| B3, either bracketing (486) | 24 (1,068) | 20 (1,072) |

The coordinator reran B1 and B2 on ten other seeds and got the same sizes:
B1 works at 6 for both, B2 at 16 for adding only (9 of 10) and at 20 with
the gate (6 of 10 at 16, 10 of 10 at 20).

- **The network does not choose the operators as gates.** When any input may
  gate any neuron, the share of gate weight on the operator inputs stayed at
  chance (0.17 and 0.21 against 0.20).
- **Reuse of the inner task is real but partly a warm start.** After B1 and
  B2, B3 took a median of 362 steps against 1,300 alone. A control that
  first taught B1 with shuffled answers also sped B3 up, to 788 steps, so
  about half of the gain is general.
- **Held-back operator pairs were not answered** above the floor of always
  giving the commonest answer (0.44 against a floor of 0.43; 0.24 with the
  gate).
- **Side finding.** With this network and cross-entropy, B3 needs 24 hidden
  neurons, not the 128 of earlier rounds.

**What it means.** A gate on a whole neuron is not the multiplying circuit
these tasks want. It helped shared outputs (finding D5) because there the
task must flip a neuron's sign; here it only adds connections. This is a
first negative for "attention will arise once a multiplying connection
exists". The untried form is a true product of two inputs.

**How sure.** Fair. The direction held on every task and on the
coordinator's seeds. Differences of one size step are within the grid's
coarseness, and one learning rate was used. B4 was not run.

### J6. Positive, with two negatives inside. Mastery of a skill from instructions reaches 0.99 on tasks never trained, but only when the instruction is written for the network; it cannot yet learn that writing itself, and node vectors used as keys do not help.

**What was done.** The agent `instructions` measured mastery: accuracy on
whole tasks the network was never trained on, answered from the instruction
alone. It compared three ways of giving the instruction. *Direct gate*: each
hidden neuron has learned weights that read the instruction and set its
gate. *Key gate*: a task vector is computed from the instruction and matched
against a learned vector at each neuron (the node vector used as a key).
*Inputs*: the instruction is given as extra input neurons. Ten runs each,
nine registered experiments (`i002` to `i010`).

**Evidence.** Means over 10 runs. "Whole right" is the share of held-back
tasks answered correctly on every question.

| Skill (tasks trained / held back) | Direct gate | Key gate | Inputs |
|---|---|---|---|
| 4-input logic (114 / 30): accuracy | 0.99 | 0.93 | 0.995 |
| the same: whole right | 81% | 40% | 95% |
| the same, coordinator's rerun on five other seeds: accuracy | 0.977 | 0.932 | 0.989 |
| 4-input logic (50 / 30) | 0.745 | 0.681 | 0.842 |
| 4-input logic (10 / 30) | 0.48 | 0.48 | 0.51 |
| Number relations (30 / 10), offset written as six on-or-off neurons | 0.58 | 0.63 | 0.75 |
| Number relations (30 / 10), offset written as one signed number | 0.72 | 0.72 | 0.94 |
| Logic and number on one network with one output: logic | 0.90 | 0.80 | 0.92 |
| the same: number | 0.74 | 0.71 | 0.94 |

- **Mastery can be pushed close to full.** It rises with the share of the
  skill that is trained: 0.48, 0.57, 0.75, 0.89, 0.99 for 10, 25, 50, 80 and
  114 of 144 tasks trained. Below a quarter trained it is at chance.
- **How the instruction is written is a large lever.** Writing the number
  offset as one signed number lifted mastery from 0.75 to 0.94.
- **Node vectors used as keys do not beat the direct gate**, and cost 1.4 to
  1.7 times the stored numbers.
- **Learning the structure failed again.** A free vector per task, fitted
  from 8 of a new task's 16 questions, gave 0.71 on the other 8, no better
  than a fresh small network (0.68). The hand-written instruction gives 0.96
  with no questions at all.
- **Two skills share one network and one output** at 0.92 and 0.94, but only
  with the instruction as inputs. Gates cost about half the compute and lose
  about 0.2 on the number skill.
- **Nearly every neuron fires.** In the coordinator's rerun, 97 to 100% of
  hidden neurons fired for a task. Nothing here makes firing sparse.

**What it means.** A skill can be mastered from instructions, which is the
first clear case of "mastery approaching 100%" on held-back tasks. The
weakness is that a person wrote the instruction. This is the third round in
which the network failed to find that structure for itself, and it is now
the main open problem on this line. The node-vector hypothesis has a second
negative result (the first was finding J2).

**How sure.** Fairly sure for 4-input logic and numbers (gaps of 0.05 to
0.2 against a run-to-run spread of 0.04 to 0.1; the coordinator's rerun
agrees). Not reliable for ranking the three ways on 3-input logic. Tasks are
tiny (16 questions).

### J7. Negative for the one-network milestone on the task ladder. The best rule costs 1.6 times the compute of separate networks, and the reason is now clear.

**What was done.** The agent `ladder` asked the milestone question directly:
can one network be taught the 16 tasks of the task ladder for less compute
than 16 separate networks, if each task touches only the neurons it needs?
Everything used cross-entropy loss. Compute counts multiplications and
additions only on neurons that lie on a path to the asked task's answer. Ten
runs per rule.

**Evidence.**

| Rule | Compute against 16 separate networks, median (range) | Hidden neurons at the end | Memory against separate networks |
|---|---|---|---|
| Every task reads every earlier neuron (round four's rule) | 2.22 times (1.67 to 3.37) | 30 | 1.23 times |
| Each task keeps only the 8 earlier neurons it relies on most | 1.61 times (1.16 to 2.06) | 36 | 1.13 times |
| The same with shared outputs and a gate per task | 1.98 times | 42 | 1.13 times |
| 16 separate networks | 1 | 57 in total | 1 |

No run of any rule came in below the separate networks. The coordinator's
rerun of the 8-neuron rule on three other seeds gave 1.91 times, with all 16
tasks kept and 32 hidden neurons against 58.

- **Cross-entropy alone cut the network by two thirds.** Round four's climb,
  with squared-error loss, ended at 99 hidden neurons. This one ends at 30.
- **Why there is no break-even.** The three large bracket tasks (B2, B3, B4)
  are 99% of the compute in every arm, and each takes about 8,000 training
  steps whether or not earlier neurons exist. Reuse saves neurons. It does
  not save steps, and steps are what cost.
- **Shared outputs work on the whole ladder**: one yes-or-no output and one
  number output, with a gate per task, kept all 16 tasks on 10 of 10 runs.
- **The bracket tasks share a core.** B4 relies on all 30 hidden neurons, B3
  on 26, B2 on 17 and B1 on 8, each set inside the next.

**What it means.** The milestone will not be reached by trimming
connections. It needs reuse to cut the *number of training steps* on the
expensive tasks. There is one sign that this is possible: in the `brackets`
agent's setting (weights left open, the Adam optimiser, a fixed size), B3
took 362 steps after B1 and B2 against 1,300 alone (finding J5). The climb
here freezes old neurons and grows new ones, and saw no such saving. The
next test is the milestone on B1 to B4 only, with weights left open.

**How sure.** Firm that no rule here gets below 1. The order of the rules
between 1.4 and 2.0 is not reliable.

### J8. Mixed. One network can hold a small game while learning Connect Four, but holding it slowed Connect Four, and the head start is not a saving.

**What was done.** The agent `games` asked whether one network of fixed size
can learn Connect Four and keep an earlier, smaller game above 0.90. The
small game is three in a row on a 4 by 4 board with falling pieces. Its
score is exact: the share of all 23,930 reachable positions where the move
keeps the perfect-play result. Mixed lessons here means: every 200 Connect
Four games, test the small game, and if it is below 0.93, train on the
positions it got wrong alongside a normal Connect Four batch. Three runs per
arm, with a search of 50 positions per move.

**Evidence.** "Score" for Connect Four is the solver ladder with no search.

| Arm | Small game at the end | Connect Four score at 3,200 games | at 4,000 games |
|---|---|---|---|
| From random weights, Connect Four only | not taught | 0.384 | 0.423 |
| Small game first, then a fixed share of small-game games (50 per 200) | 0.80 to 0.83 | on pace at 1,600 games (0.26 to 0.32 against 0.19 to 0.28) | not run |
| Small game first, then mixed lessons | 0.972 to 0.977 | 0.286 | 0.256 |

- **Mixed lessons hold the small game**: at or above 0.93 on every test but
  one. The coordinator's rerun of three cycles with a different seed held it
  at 0.957 to 0.958.
- **They slowed Connect Four**: behind on all three runs at 4,000 games.
  The cause was not separated. The coordinator's short rerun cannot check
  this, because it stops at 600 games.
- **The head start is not a saving.** Counting the 3,000 small-game games
  played first, a score of 0.20 was reached after 5,200 to 6,000 games,
  against 1,600 to 2,200 from random weights.
- **Three games on one network** (tic-tac-toe, the small game, Connect
  Four; one run): 0.8996, 0.955 and a Connect Four score of 0.092 after 800
  games. Tic-tac-toe is the easiest to overwrite.
- **A finer yardstick** now exists for early training: the win rate against
  the solvers that look one and two moves ahead, 400 games each.

**What it means.** The same pattern as on the task ladder (finding J7):
earlier learning can be kept, but so far it does not make the next thing
cheaper once its own cost is counted. The repair also leans on a perfect
solver for the small game, which Connect Four does not have.

**How sure.** Fair. Three runs per arm, 4,000 games at most, a smaller
search than the champion's. All 338 tests pass when the coordinator runs
them.

### J9. Mixed. A reader that first finds the board reads it anywhere; a seeing skill was joined to a symbol skill with no new labels; a curriculum of easy patch tasks again did not help.

**What was done.** The agent `perception` fixed round four's weakness, a
board reader that broke when the board moved by half a cell. The new reader
has a first step, a *locator*, that finds the corner of the grid and the
size of a cell from the whole picture; the board is then cut out and read.
It also ran a seeing curriculum, a movement task and a digit task.

**Evidence.**

| Test | Result |
|---|---|
| Whole boards read correctly, 500 unseen positions, 100 training pictures | 98.7% (three runs) |
| The same with the board anywhere in the picture, 1,000 pictures | 96.5% |
| The unchanged champion playing through the reader | 0.685, against 0.705 from symbols (one run) |
| The champion with the board anywhere | 0.49: a 5% misread rate compounds over about 15 reads a game |
| Where it breaks | smaller cells (42% of boards at 5 pixels), noise (14%), brightness changes (45 to 64%), low contrast (70%) |
| A second, closer look at the board | lifts 5-pixel cells from 42% to 96%; does not help noise or lighting |
| Digits drawn by code, 1,000 pictures | 98.5% named correctly |
| A digit reader placed in front of a part that knows "equal" and "less" on symbols, with no labelled pairs | 98.4% of pictured pairs right |
| The same task learned from labelled pairs alone | 69 to 80%, about what always answering "no" scores |
| Which column was just played, from two pictures | 100% after 10 training pairs |

The seeing curriculum, with whole boards right after 10 board pictures (six
runs per arm): from nothing 52.1%; taught four patch tasks first, weights
open, mixed lessons 35.2%; the same without mixed lessons 45.7%; taught and
frozen 4.4%. The four patch tasks (edge, edge direction, disc or hole,
bright or dim) each reached 99% in 50 to 100 steps.

**What it means.**

- **Joining works.** A seeing skill placed in front of a symbol skill gave
  the pair's answer with no labels for the pair. That is the cleanest case
  so far of an earlier skill making a new one nearly free, and it came from
  a shared channel, not from shared hidden neurons.
- **The easy curriculum does not carry.** This is the second negative. The
  patch tasks may simply be too easy to hold anything the board needs.
- **Noise and lighting are the open weakness**, and were never trained on.

**How sure.** Good for the reader on the trained view (three runs). The
coordinator's rerun with a seed the agent did not use, on 300 pictures, gave
98.6% of boards on the trained view and 95.8% with the board anywhere. The
champion scores are one run each. The curriculum result is six runs per arm
and agrees with round four.

## K. Round six (in progress, 2026-12-13)

### K1. Positive, and a first. The one-network milestone is reached on the four bracket tasks: one network learned them for less compute than four separate networks.

**What was done.** The agent `milestone` taught the bracket tasks B1, B2, B3
and B4 to one network, one after another, with weights left open. Each step
trains the new task plus the two earlier tasks doing worst (mixed lessons);
every task is tested every 10 steps. It compared the total compute with four
separate networks, one per task. Compute counts every multiplication and
addition: training, lessons on earlier tasks, tests, and failed attempts.
Both sides use the same learner (two hidden layers of tanh neurons,
cross-entropy, Adam), and each side's size was chosen the same way, as the
size with the lowest compute.

**Evidence.**

| Comparison | Compute of one network over four separate networks |
|---|---|
| Agent, ten runs | 0.71 (range 0.59 to 0.90) |
| Agent, ten other runs | 0.74 (0.66 to 0.95) |
| Coordinator, ten runs on seeds the agent did not use | 0.73 (0.47 to 0.90) |
| Coordinator, each side at its own best learning rate (see below) | 0.85; below 1 on 7 of 10 runs |
| The same, with lessons only on tasks that have slipped | 0.78; below 1 on 8 of 10 runs |

All four tasks were right on every question in every run. The one network
has 44 hidden neurons and stores 2,168 weights against 8,739 for the four
separate networks (0.25 times).

**The coordinator's audit.** The agent used one learning rate, 0.03, for
both sides. The coordinator tried others. The separate networks are cheaper
at 0.1 (2.61 thousand million operations against 3.48 at 0.03); the one
network is cheapest at 0.05 (2.23). With each side at its best, the ratio is
0.85, not 0.71, and three runs in ten came in above 1. So the milestone
holds, by a smaller margin than first reported. The sizes were chosen at a
learning rate of 0.03 and were not re-chosen.

**What makes it work, from the controls.**

- **The order.** B4 first costs 1.42 times the separate networks. All four
  taught together from the start costs 2.32 times. Easy to hard is what
  pays.
- **It is reuse, not a warm start.** After B1 to B3 with their real answers,
  B4 took 263 steps. After B1 to B3 with shuffled answers it took 1,013,
  slower than from nothing (500).
- **Not size.** Four fresh networks of the shared size cost the same as the
  separate networks.
- **Enough room.** At 24 hidden neurons the one network cost 4.3 times the
  separate bill.
- **Lessons on earlier tasks are 42% of the bill.** Giving them only when a
  test shows a task has slipped brought the ratio from 0.71 to 0.58 at the
  agent's learning rate.

**What it means.** For the first time, learning one thing after another on
one network cost less than learning each alone, with nothing forgotten.
Round five's answer was "no" because its learner froze old neurons and grew
new ones, which saved neurons and not steps. Leaving weights open lets an
earlier task shorten the training of a later one.

**Limits.** Four tasks that are nested inside one another. One learner.
Every neuron still fires on every question. Not yet tried on the whole
16-task ladder, or on tasks that do not share structure.

**How sure.** Fairly sure the ratio is below 1 for these four tasks: 30 of
30 runs at the agent's learning rate, and a median below 1 with each side at
its best. Not sure of its size.

### K2. Positive. Shown as symbols, the number tasks reuse the neurons built from numbers, and the symbols' vectors take on the order of the numbers, but only where the task needs order.

**What was done.** The agent `streams` ran the first test of the road to
language. Tasks on the digits 0 to 7 (add, less, equal, one more) were shown
not as numbers but as symbols: one input neuron per symbol at each position.
Each digit symbol was also given a short learned vector of three numbers,
shared across positions, which is what a language model calls an embedding.

**Evidence.**

| Question | Result |
|---|---|
| Do the digit vectors line up in order of value? (rank correlation between distance in value and distance between vectors) | "less" 0.97; "add" 0.81; "one more" 0.12; "equal" -0.05 |
| The same on the coordinator's seeds | "less" 0.98; "add" 0.79; "one more" 0.06; "equal" 0.08 |
| New hidden neurons needed for the four tasks as symbols, after learning them as numbers | 0, against 5.5 from nothing |
| Training steps for the same | 755, against 1,085 from nothing and 1,290 after a warm start on shuffled answers |
| Does the number 3 set the same hidden neurons going as the symbol 3? | Yes: similarity 0.64, against -0.09 with other digits. But a network taught both at once from nothing matches as well, so this comes from sharing one answer layer |
| Sums never trained on, numbers as input | 0.91 right |
| Sums never trained on, symbols as input | 0.08 to 0.15, which is chance |
| Sums never trained on, symbols fitted onto a network already taught numbers | 0.47 (coordinator's seeds: 0.54), against 0.07 for the shuffled control |
| A real stream, one symbol at a time, with delayed connections | learned on 10 of 10 runs, at 2.4 to 3 times the compute of fixed positions |

![The learned vectors of the digit symbols](images/digit_vectors.png)

**What it means.**

- **A symbol's vector takes its meaning from the task.** Where the task
  needs order (less, add), the vectors for 0 to 7 line up in order. Where
  it needs only sameness (equal), they do not. Nobody designed that space.
  This supports the design hypothesis in [[From skills to language]]: keep
  one learned space and do not build a second one by hand.
- **Symbols alone do not generalise; symbols grounded in numbers do.**
  Trained from symbols only, the network cannot answer a sum it has not
  seen. Fitted onto a network that already knows numbers, it answers about
  half. Meaning learned through one channel carried into another.
- **A stream costs more than fixed positions**, as expected, and needed
  memory, so delayed connections were justified there.

**How sure.** High for the ordering of the vectors (two agents' seed sets
and the coordinator's). Good for the reuse of neurons. Medium for the
held-back sums: the figure moved between 0.47 and 0.62 across seed sets, and
it does not beat the simple rule "a + b is the same as b + a" (0.59 to
0.64). Every network here is tiny.

### K3. Positive, with a plain cause. A learner that picks its own next task learns the task ladder with less work than a fixed order, mostly because it stops training tasks it has already learned.

**What was done.** The agent `chooser` put all 16 tasks of the task ladder
on one network of 40 hidden neurons with weights left open, and let a rule
choose which task to train at each step. The rule the project owner asked
for is **learning progress**: train the task whose loss has been falling
fastest. Work counts multiplications and additions in training and in
tests, including a check of all 16 tasks every 25 steps. Ten runs each.

**Evidence.**

| Way of choosing the next task | Work, thousand millions of operations (median) |
|---|---|
| Learning progress | 3.06 |
| A random task among those not yet learned | 3.10 |
| The task with the largest loss | 3.17 |
| All tasks at every step | 3.55 |
| A random task at every step | 4.15 |
| The fixed order, easy to hard | 4.21 |
| Hard to easy | 5.41 |

Every way learned all 16 tasks on every run. The coordinator's rerun on
five other seeds gave learning progress 3.01, random among those not yet
learned 3.60, and the fixed order 4.04.

- **Most of the saving is from skipping tasks already learned.** Learning
  progress was 1% below "random among those not yet learned" on the agent's
  first ten seeds and 9% below on ten more. The agent does not count that
  as a result.
- **The learner does not rediscover the hand-written order.** Agreement
  between the order in which tasks were learned and the hand-written order
  was 0.78 for learning progress and 0.79 for a random task each step
  (1 means identical). Small tasks come first whatever is chosen.
- **The stall signal points at the right tasks.** With only 12 hidden
  neurons, the first task to stall was the calculator task or a bracket
  task on 10 of 10 runs. Adding a neuron on each stall, starting from 4,
  learned all 16 tasks and ended at 22 hidden neurons, at about four times
  the work of starting with 40.

**The coordinator's check of the milestone on the whole ladder.** With the
same learner, the coordinator trained each of the 16 tasks alone on its own
network, at the size that made it cheapest, and compared (ten seeds the
agent did not use; `growing_networks/work/coordinator/ladder_ratio.py`).

| One network of | Work against 16 separate networks (median) | Runs below 1 |
|---|---|---|
| 24 hidden neurons | 7.80 times | 0 of 10 |
| 40 hidden neurons, the agent's size | 1.48 times | 0 of 10 |
| 56 hidden neurons | 1.14 times | 2 of 10 |
| 72 hidden neurons | 1.03 times | 4 of 10 |
| 96 hidden neurons | 1.03 times | 4 of 10 |

So on the whole ladder, with a larger network and a learner that chooses
its own task, **one network now costs about the same as 16 separate
networks**. That is down from 2.2 times in round five and 5.7 times in
round three. It is not yet below 1. One caution: the cheapest separate
networks for B2 to B4 were the largest size tried (56), so they might be
cheaper still at a larger size.

**What it means.** A task chooser is worth having, and the simplest version
(do not train what is already learned) gets most of the benefit. The idea
that curiosity would find the right order by itself is not supported at
this scale: the order barely matters as long as learned tasks are skipped.
The size of the shared network matters a great deal, and bigger was
cheaper.

**How sure.** Firm that choosing beats the fixed order (direction held on
30 of 30 runs across three sets of seeds). Fair for the whole-ladder ratio:
ten runs, one learner, sizes from a coarse list.

### K4. Positive on firing, negative on cost. With neurons that can be silent, each task fires about 8% of a shared network, and watching which neurons fire now identifies a task's neurons. Compute is still above separate networks, and regions do not follow skills.

**What was done.** The agent `sparse` put 32 tasks on one shared network
with shared outputs and compared five kinds of hidden neuron: tanh; ReLU;
ReLU with a small penalty on activity; a hard gate per task; and ReLU with
the gate and the penalty together. The tasks were either in three skills
that use different inputs (logic on the first three inputs, logic on the
last three, arithmetic on both) or random. Ten runs each. The work was done
before the machine restart; a second agent rechecked one headline of each
experiment afterwards, and so did the coordinator.

**Evidence.**

| Kind of hidden neuron | Share of hidden neurons firing on a question | All 32 tasks kept |
|---|---|---|
| tanh | 99% | 10 of 10 runs |
| ReLU | 48% | 10 of 10 |
| Hard gate per task | 90% | 10 of 10 |
| ReLU, gate and activity penalty together | 8% (three skills), 5% (random tasks) | 10 of 10 |

The coordinator's rerun on three other seeds gave 6.4%, 6.8% and 9.7% for
the last row on the three-skill set, with all 32 tasks kept.

- **Watching now works.** Ranking a task's neurons by whether they fire
  scored 0.97 against switching each neuron off (0.5 is a coin toss). A
  stored node vector scored 0.88 and a gradient probe 0.87. On tanh
  networks watching scored 0.51 to 0.60 (finding J2). The coordinator's
  rerun on five other seeds: 0.97 for watching, 0.87 for both others.
- **Compute per question is still above separate networks.** Counting only
  neurons that fire: 1.76 times on the three-skill set and 1.12 times on
  random tasks. Counting also the sum a ReLU neuron must compute to learn
  that it is silent: 5.9 and 4.8 times.
- **Training compute is far above**: about 32 times separate networks on
  the three-skill set. Separate networks are almost free here, because each
  of these tasks needs less than one hidden neuron.
- **Regions do not follow skills.** Two tasks of one skill share 27% of
  their neurons; two tasks of different skills share 20%. Taught one after
  another, a new skill took almost no unused neurons (0.8% of those it
  used, against 76% expected by chance): it reused what was there.

**What it means.**

- **The project owner's question is answered: no separate sparsity reward
  is needed to get sparse firing, but a cost on activity is.** ReLU alone
  gives 48%. The gate alone gives 90%. Together with a small activity
  penalty they give 8%.
- **The simpler method wins once neurons can be silent.** Looking at which
  neurons fire is better than any stored or computed vector. This is the
  third result against keeping a vector at every neuron.
- **Sparse firing alone does not reach the milestone.** A silent ReLU
  neuron still costs the sum that found it silent. Only a gate decided
  before the sum is computed makes a silent neuron free.
- **Emergent regions by skill did not appear.** The network packs tasks
  into whatever neurons it has, and overlap is nearly as large across
  skills as within one.

**How sure.** High for the firing shares and for watching. Fair for the
cost ratios, which are on tiny six-input tasks where separate networks are
at their cheapest. Weak for anything about skills: the gap is 0.02 to 0.07.

### K5. Positive. A neuron that multiplies two sums halves the network on selection, the calculator task and B1, and a network given both kinds keeps only the multiplying ones.

**What was done.** In round five a gate on a whole neuron did not pay
(finding J5). The agent `pointer` tried the form left untested: a **product
neuron**, whose output is the product of two weighted sums of its inputs.
It built the pointer task, the smallest task that is purely selection: the
input is k items and a pointer naming one, and the answer is the item
named. It compared four kinds of network by the smallest number of hidden
neurons at which at least 8 of 10 runs learn every question. Part of the
work was done before the machine restart and part after; the handoff says
which.

**Evidence.**

| Pointer task with k items | Adding only | Gate | Product neurons | Softmax group |
|---|---|---|---|---|
| k = 2 | 2 | 2 | 1 | 1 |
| k = 4 | 5 | 4 | 2 | 2 |
| k = 8 | 8 | 8 | 4 | 3 |

| Task | Adding only | Product neurons | Training work, product against adding |
|---|---|---|---|
| Calculator | 8 neurons | 4 | 0.59 times |
| B1 | 6 | 3 | 0.29 times |
| B2 | 20 | not learned up to 48 | |

The coordinator's reruns on seeds the agents did not use agree. Pointer
task with 8 items: 4 product neurons learned on 10 of 10 runs, 4 adding
neurons on 0 of 10. Calculator: 4 product neurons 10 of 10, 3 product
neurons 0 of 10, 8 adding neurons 10 of 10, 4 adding neurons 0 of 10, with
training work 0.37 times. B1: 3 product neurons 10 of 10.

- **The network chooses multiplication.** Starting with 8 adding and 8
  product neurons and removing every one not needed, no adding neuron was
  kept, on 60 of 60 runs.
- **A growth rule does not, yet.** A rule that tries both kinds when
  learning stalls picked a product neuron only a third of the time, and
  ended with a larger, costlier network than always adding product neurons
  (six runs).
- **Shares that add up to one generalise.** A softmax group, which is an
  activation function over a group of neurons whose outputs add up to one,
  answered held-back pairings of pointer and item at 1.00 on 10 of 10 runs.
  Adding, gate and product networks scored about 0.00, below the floor of
  0.25. But the softmax circuit was built by hand, with one small circuit
  reused at every position, so this is not attention arising by itself.
- **Limits of the product neuron.** It failed on B2, which has three
  terms; one layer of products can only combine two things. It also learned
  nothing when the pointer was given as a binary code and not as one input
  per item.

**What it means.** The right multiplying building block is a product of two
sums, not a gate on a whole neuron. With it, the calculator needs half the
neurons and about half the training work. To the project owner's question,
whether this road supports attention: the parts are now identified. A
product gives the score, a softmax group gives the shares, and reusing one
circuit at every position gives generalisation. The first exists, the
second was built and tested here, and the third (a reusable module) is
still missing from the formal language. Growth does not yet find these by
itself.

**How sure.** High for the sizes on the pointer task, the calculator and
B1 (two agents' seeds and the coordinator's). Weaker for B2 and for the
growth rule.

### K6. Mixed. Counting from pictures joins the number tasks with no new labels. A meaning is partly shared across channels. Easier seeing tasks first did not help, for the third time.

**What was done.** The agent `perception` built the seeing ladder the
project owner described, ending in counting: pictures of 1 to 7 lines, with
the count as the answer. It then placed that reader in front of a part of
the network that already knows "less", "equal" and "add" on numbers. Part of
the work was done before the machine restart and part after.

**Evidence.**

| Test | Result |
|---|---|
| Exact count of lines on unseen pictures, from 100, 300, 1,000 and 3,000 training pictures | 44%, 63%, 82%, 92% (four runs). Guessing the commonest count scores 15% |
| The same, coordinator's rerun on a seed the agents did not use | 49%, 66%, 84%, 93% |
| "Which picture has more lines", with no labelled pairs | 93.5% of 2,000 unseen pairs (always answering "no" scores about 70%) |
| The same learned from labelled pairs alone | 76.8% with 100 pairs, 90.4% with 1,000 |
| "Equal", and the exact sum, with no labelled pairs | 88.6%, 81.3% |
| A count never shown in training (6 held back) | 2.6% exact; 99.8% within one |
| A reader trained on lines, tested on dots | 66.5% (coordinator's rerun: 68%) |
| One network naming a number given as a number, lines, dots or a pictured digit: does the hidden activity for a number in one channel pick out the same number in another? | 49% of the time. Chance is 14%; four separate networks score 11% |
| Lower rungs first (light or dark, contrast, edge direction, shape, colour), then counting from 300 pictures | 63.3%, against 63.6% from nothing and 65.9% after rungs with shuffled answers |
| Board reader at heavy noise, after training on varied noise and lighting | 47% of boards, up from 13.5%. Brightness changes 83 to 90%, up from 45 to 64% |

**What it means.**

- **Joining through a shared channel works again.** A new seeing skill gave
  "more or fewer" for free once it spoke the number code, as the digit
  reader did in round five. Labelled pairs needed about 1,000 examples to
  catch up.
- **A meaning is shared in part.** The number 3 as a number, as three lines
  and as three dots set partly the same hidden neurons going: well above
  chance, well short of the same. This is the first measurement of the
  project owner's "experience the meaning as well as name it".
- **The answer code blocks counts never seen.** With one output per count,
  an unseen count cannot be given, though the reader lands within one of
  it. A code that carries order should fix this.
- **Easier tasks first did not help.** This is the third negative (rounds
  four, five and six). Part of this test was flawed: later rungs overwrote
  earlier ones.

**How sure.** Good for the counting curve and the join (two to four runs
and the coordinator's rerun). Fair for the shared meaning (two runs, one
network shape). Weak for "rungs do not help": the shuffled control itself
swung from 59.5% to 72.3%.

### K7. Negative, about method. At 3,000 games, no Connect Four design choice could be told apart from the spread between two runs of the same design.

**What was done.** The agent `games` built the standard curves the project
owner asked for: twelve measures per training run, each drawn against games
played, one line per run (`experiments/c4_curves.py`,
`experiments/compare_runs.py` in the games working copy). It then trained
the 81,885-weight network from random weights to 3,000 games, four times
with the same design and once with each of eight changes.

![Connect Four training curves, one line per run](images/c4_round6_curves.png)

**Evidence.** "Level" is the mean score on the solver ladder, with no
search, at 2,600, 2,800 and 3,000 games.

| Run | Level |
|---|---|
| Baseline, four runs that differ only in their seed | 0.219, 0.097, 0.132, 0.077 |
| Random draw of the move for 4 moves (baseline is 12) | 0.250 |
| Random draw for the whole game (42 moves) | 0.109 |
| 2 convolution layers; 5 convolution layers (baseline 3) | 0.166; 0.153 |
| 32 detectors per layer; 16 detectors (baseline 64) | 0.176; 0.094 |
| Learning rate 0.0003; 0.003 (baseline 0.001) | 0.092; 0.133 |

Every arm lies inside the range of the four baseline runs, 0.077 to 0.219.

- **Random draws for the whole game**, the project owner's suggestion, did
  not help at this length, and it saw fewer distinct positions, not more:
  32,064 against 44,353 to 48,366.
- **A network of 11,325 weights** (16 detectors) reached 0.094 in two
  thirds of the processor time.
- **Dead units stay rare** (about 0.2% of units) except at the high
  learning rate (1.0%). No unit's output blew up in any run.
- All 338 tests pass, also after the perception code was merged in.

**What it means.** The honest reading is that this experiment was too
short and had too few runs to see anything but a large effect. One run per
design cannot be read when two runs of the same design differ by 0.14. Any
Connect Four comparison needs at least four runs per design, or a
yardstick with less noise. The one arm worth repeating is the random draw
for 4 moves. For the small networks the lesson is the same one already
adopted: compare medians over many seeds, never single runs.

**How sure.** High that the spread is large (four runs). Nothing can be
said about whether any arm truly equals the baseline.

## L. Round seven (in progress, 2026-12-13)

### L1. Negative, with one positive inside. One network can learn a small language of arithmetic, but it does so by memorising and costs 5 to 10 times separate networks. Only "add" before "subtract" carried anything over.

**What was done.** The agent `language` gave one network five kinds of
sentence on the digits 0 to 7: `a < b`, `a + b`, `a - b`, `next a` and
`max a b`, 235 sentences in all. The task is to give the last symbol. Every
symbol has one learned vector of four numbers, shared by all sentence
kinds. A third of each kind was held back from training. Thirteen
registered experiments, ten or more runs each.

**Evidence.**

| Question | Result |
|---|---|
| Compute of one network against five separate networks, both tuned | 5.3 to 9.9 times |
| The same, with the kinds taught one after another | 14.9 to 32.5 times |
| Held-back sums right, 20 hidden neurons | 0.04. The commonest answer scores 0.05 |
| Held-back sums right, 4 hidden neurons with weight decay | 0.42, the best of six settings |
| The rule "a + b equals b + a" | 0.64 |
| "Subtract" held-back sentences right, after "add" was taught first | 0.38, against 0.08 from nothing and 0.07 after "add" with shuffled answers |
| The same on 30 further seeds; and the coordinator's 20 seeds | 0.375 against 0.061 and 0.064; 0.337 against 0.058 and 0.037 |
| "Add" after "less" | no gain on 20 seeds (0.29 against 0.29 and 0.31) |
| Digit vectors ordered by value | rank correlation 0.66, above the shuffled cutoff on 10 of 10 runs |
| A new symbol `8` shown only in "less" and "next" sentences, then asked in sums | 0.14 to 0.20, against 0 to 0.08 for controls; weak |

**What it means.**

- **A network with room memorises.** With 20 hidden neurons it gets every
  training sentence right in about 70 steps and answers nothing new. Only
  when squeezed to 4 hidden neurons, with weight decay, does it find a rule
  that carries to sentences it has not seen. This agrees with the old
  finding that small networks generalise and large ones memorise, and it is
  a reason to keep minimising work.
- **Sharing did not pay here.** Five sentence kinds on tiny numbers are too
  cheap alone and share too little for one network to win. This is the
  same pattern as the random tasks of round five.
- **One real case of carry-over between kinds**: "add" then "subtract",
  which are the same table read two ways. It held on three sets of seeds
  and the coordinator's. It appeared only in the squeezed network.
- **The digit vectors again took on order** without being told to.

**How sure.** High for the cost and for "add" before "subtract" in the
squeezed network. Low that it carries to other sizes or pairs. The step of
reading one symbol at a time was not done. All networks are tiny.

### L2. Positive. Two layers of product neurons learn the large bracket tasks with half the neurons, and a growth rule now chooses product neurons by itself.

**What was done.** A product neuron outputs the product of two weighted
sums of its inputs. In round six one layer of them halved the calculator
and B1 but could not learn B2. The agent `products` stacked two layers,
repaired the growth rule that had chosen badly, and tested whether a
softmax group can be found by a rule and not built by hand.

**Evidence.** Smallest number of hidden neurons at which at least 8 of 10
runs learn every question, two hidden layers on both sides.

| Task | Adding only | Product neurons | Training work, product against adding |
|---|---|---|---|
| B2 | 16 | 8 | about 4 times lower |
| B3 | 24 | 10 | 1.6 times higher |
| B4 | 16 | 6 | about 6 times lower |

The coordinator's rerun on ten seeds the agent did not use: 8 product
neurons learned B2 on 10 of 10 runs and 8 adding neurons on 0 of 10; 3
product neurons learned B1 on 10 of 10 and 3 adding neurons on 0 of 10.

- **Why one layer failed.** One layer of products can combine two things;
  B2 has three terms. A task that is one high-order term (parity of 3 or 4
  inputs) is learned by 2 neurons in two product layers and by no single
  layer up to 24. The second layer is the one that matters.
- **The growth rule now chooses products.** The old rule scored a trial
  neuron by the fall in loss per connection added, which cancelled the
  product neuron's faster learning against its higher cost. Scoring by the
  fall in loss per unit of work chose products on 70 to 100% of additions
  and ended with half the neurons of always adding.
- **A softmax group was chosen by a rule**, on 10 of 10 runs, when the
  rule's score included held-back pairings, and then scored 1.00 on test
  pairings. With training loss alone it was never chosen. The reuse of one
  circuit at every position was offered ready-made, not found; without it
  the group scored 0.16.
- **Products do not help on held-back pairings** of operator and number on
  the calculator and B1. They were at or below the commonest-answer
  baseline (0.06 to 0.09 against 0.19).
- **Definitions.** The product neuron can be written as the existing gate
  with identity functions, so it needs no new building block. The softmax
  group is an activation function over a group. Reuse needs tied weights.
  The agent's proposal is on the board.

**What it means.** Multiplication pays on the tasks that carry most of the
ladder's cost, B2 to B4, which are 99% of it. It makes networks smaller and
mostly cheaper to train. It does not by itself make them answer
combinations they have not seen: that came only from shares that add up to
one together with reuse at every position, and a rule will choose that
only if it is scored on held-back questions.

**How sure.** High for the sizes on B1, B2 and B4. Less for B3 (product
learned on 9 of 10 runs, and its training cost more). The adding sizes for
B2 to B4 are upper bounds, since sizes below 12 were skipped.

### L3. Positive. A count never shown can be given once the answer is a single number, and a shape-and-colour pair never shown can be named once the shape reader cannot see colour.

**What was done.** The agent `perception` tested two kinds of answering
something never shown. For counting, it replaced the answer of seven
yes-or-no outputs with one number. For objects, it made pictures of one
object with one of four shapes and four colours, held back some pairs (for
example a red triangle is never shown), and asked for both. Four runs each.

**Evidence.**

| Counting lines, with a count held back from training | Seven outputs | One number |
|---|---|---|
| Count 6 held back: exact | 2.2% | 75.7% |
| Count 4 held back | 3.5% | 86.3% |
| Counts 6 and 7 held back | 0.0% | 63.8% |

| Shape and colour, on pairs never shown together | Both right |
|---|---|
| One output per pair | 0.0% |
| A shape output and a colour output on one body | 8.1% (colour 98.9%, shape 9.0%) |
| The same, with the shape output given the picture with colour removed | 87.3% with 4 pairs held back; 88.1% with 8 |
| Coordinator's rerun of the last two rows on another seed | 2.5% and 88.9%; 0.3% and 84.9% |

| "What colour is the triangle?", two objects in the picture | 2,000 pictures | 6,000 pictures |
|---|---|---|
| Plain network | 68.0% | 95.3% |
| Product neurons | 78.5% | 98.1% |
| Softmax group | 97.8% | 99.9% |

- **Counting from 300 pictures** rose from 66.6% to 81.4% by also showing
  each picture flipped and turned. A body first taught "is there a line in
  this patch" did not help (68.9%, against 61.8% for its shuffled control).
- **The ordered answer cost shared meaning.** The share of numbers whose
  hidden activity matches across channels fell from 47.9% to 36.3%.
- **The fix has a cost**: accuracy on trained pairs fell from 99.8% to 91%.
- With two objects that are both never-shown pairs, every network answered
  below chance: it gives the colour that shape usually had.

**What it means.**

- **The form of the answer decides what can be answered.** One output per
  count has no way to say an unseen count. One number does.
- **A network takes any shortcut the data offers.** The shape output used
  colour as a hint, because each colour came with only some shapes.
  Recognising an object as a combination of known parts worked only when
  each part's reader was kept from seeing the other part. That is a
  designed separation, not one the network found.
- **Selection again wants a softmax group**: it needed a third of the
  pictures, as on the pointer task (finding K5).

**How sure.** High for the counting result and for the shape-and-colour
failure and fix, on these synthetic pictures. Moderate for the two-object
ordering.

### L4. Positive, narrowly. The one-network milestone is reached on the whole task ladder: 16 tasks on one network for about 0.85 times the compute of 16 separately tuned networks.

**What was done.** The agent `ladder16` took the round-six result from four
tasks to all 16 tasks of the task ladder. One network was taught the tasks
in easy-to-hard order with weights left open. A task already learned is not
trained again, and an earlier task gets a lesson only when a test shows it
has slipped. The other side is 16 separate networks, one per task. Compute
counts every multiplication and addition: training, lessons, tests and
failed attempts, on the same count for both sides.

**The separate side was made as cheap as it honestly could be.** For each
task alone the agent tried one and two hidden layers, sizes from 2 to 128
and learning rates from 0.01 to 0.3, and took the cheapest setting that
learned the task on 3 tuning runs and 20 further runs. The best sizes and
rates are inside the ranges tried, not at their edges (the coordinator
checked). That tuning cut the separate bill to 0.73 of an untuned recipe.

**Evidence.**

| Runs | One network over 16 separate networks, median | Runs below 1 |
|---|---|---|
| Agent, ten seeds not used for tuning | 0.79 | 8 of 10 |
| Agent, ten more seeds | 0.90 | 9 of 10 |
| Coordinator, twenty seeds the agent did not use | 0.86 (range 0.58 to 1.21) | 16 of 20 |
| All forty runs | about 0.85 | 33 of 40 |

Every task was right on every question in all forty runs. The one network
has 64 hidden neurons in one hidden layer and stores 5,086 weights against
14,372 for the 16 separate networks (0.35 times).

**Which part matters.** Each variant was re-tuned.

| Variant | Ratio |
|---|---|
| The result above | 0.79 |
| The four bracket tasks each with their own answer neurons, not shared ones | 0.94 |
| Two hidden layers | 1.66 |
| Tasks in a random order | 2.24 |
| Half the hidden neurons (32) | 3.83 |

- **Order, room and shared answers are what pay.** Easy to hard; a network
  with room to spare; and one set of answer neurons shared by the four
  bracket tasks.
- **Where the one network pulls ahead:** after B3, and it stays ahead. B2
  to B4 are 98% of the bill on both sides.
- **Where its bill goes:** 58% on the new task, 37% on lessons for earlier
  tasks, 5% on tests.
- **Product neurons did not help here.** With half the hidden neurons as
  product neurons the one network cost 1.5 times more, and a network of
  product neurons alone did not learn the calculator or B2 to B4 in one
  layer. (Finding L2 shows they need two layers, and here two layers cost
  more.)

**What it means.** The milestone the project owner named is reached on all
16 tasks, not only the four nested ones: learning one task after another on
one network cost less than learning each alone, with nothing forgotten and
about a third of the memory. The margin is small, about 15%, and one run in
six still comes out above 1. The history of the ratio on this ladder is 5.7
(round three), 2.2 (round five), 1.03 (round six) and 0.85 now. What moved
it was leaving weights open, teaching in order, giving the network room,
not retraining what is known, and sharing answer neurons.

**Limits.** The saving comes almost wholly from the bracket tasks, which
are nested inside one another; the twelve small tasks are too cheap to
matter either way. Every hidden neuron still fires on every question. The
agent `unrelated` is testing tasks that are not nested.

**How sure.** Fairly sure the ratio is below 1: forty runs on three sets of
seeds, against a carefully tuned separate side. Not sure it is below 0.9.
The shared side was tuned on only three seeds, so it may have a little
more to give.

### L5. Mixed. A task can switch off 96% of a shared network before anything is computed, and regions then follow skills. But each task keeps as many neurons as it would need alone, so compute per question stays at 1.2 times separate networks.

**What was done.** In round six a silent ReLU neuron still cost the sum
that found it silent. The agent `router` used a hard gate per task and
neuron: when a task's gate on a neuron is closed, that neuron's sum is
never computed. It built 24 harder tasks on eight input bits, in three
skills of eight tasks (two kinds of arithmetic on two four-bit numbers, and
parity of six or seven bits). Alone, each needs about 7 hidden neurons, so
separate networks are no longer almost free. Gates were closed by removing
the least useful fifth of each task's open gates, retraining, and
repeating while every task stayed right.

**Evidence.** Ten seeds not used for tuning; all 24 tasks right on every
run, on both sides.

| Measure | One shared network of 256 hidden neurons against 24 separate networks |
|---|---|
| Share of the shared network a task leaves switched on | about 4% (a median of 9.2 neurons) |
| Multiplications per question | 1.23 times (range 1.10 to 1.35); below 1 on 0 of 10 runs |
| The same, coordinator's two reruns on other seeds | 1.09 and 1.17 times |
| Training compute, final runs only | 7.2 times |
| Training compute, if the search for each separate network's size is counted | 0.60 times |
| Open neurons shared by two tasks of one skill; of different skills | 3.9%; 0.6% |

- **Why it stops just above 1.** After pruning, each task keeps about as
  many neurons (9.2) as its own separate network has (7.5), and each costs
  the same. The 24 tasks use 145 of the 256 neurons, about 1.4 tasks per
  neuron. Tasks are not sharing neurons; they are each renting their own.
- **Regions now follow skills**, with no extra pressure: tasks of one skill
  overlap six times more than tasks of different skills. In round six the
  figures were 27% against 20%. But the overlap is small in absolute terms.
- **A gate computed from an instruction** kept trained tasks right but did
  not answer held-back tasks (0 of 6 fully right; 0.62 to 0.67 accuracy,
  below copying the nearest trained task at 0.71 to 0.75).
- **Closed gates alone do not protect old tasks.** Teaching eight new tasks
  with no lessons kept 0 of 16 old tasks. Also freezing the incoming
  weights of the neurons old tasks use kept 16 of 16, with all 8 new tasks
  still learned.

**What it means.** The project owner asked whether too much of the network
would fire, and whether sparse firing should be rewarded. The answer after
two rounds: firing can be made as sparse as wanted, and it then costs
nothing extra. But sparse is not the same as shared. A wide network with
closed gates behaves like separate networks stored in one place. To do
fewer multiplications than separate networks, one neuron's sum has to
serve several tasks, which is what happened on the nested bracket tasks
(finding L4) and did not happen here. So the milestone depends on tasks
having parts in common, and on the learner finding them.

**How sure.** High that gates close to about 4% with every task right.
Fairly high that compute per question stays above separate networks here
(12 runs, none below 1). The 0.60 training figure depends on how wide a
size search the separate side is charged for. The best shared size, 256,
was the largest tried.

### L6. Negative, and the main open problem. One network is cheaper than separate networks only when each task contains the one before it. For every other kind of relatedness it costs more, and the cost rises as tasks are added.

**What was done.** The agent `unrelated` built families of tasks that share
different amounts, and measured the milestone ratio for each with the
round-six learner (weights left open, lessons on the two weakest earlier
tasks, both sides tuned). Ten seeds not used for tuning; every task right
on every run.

**Evidence.** Compute of one network taught the tasks in turn, over the
compute of one network per task.

| Family | What the tasks share | 2 tasks | 4 tasks | 8 tasks | 16 tasks |
|---|---|---|---|---|---|
| Nested bracket tasks | Each contains the one before | 0.64 | 0.83 | | |
| Different operations on the same two numbers | Inputs and answer neurons | 2.3 | 4.7 | 13 | 49 |
| Random tables on the same two numbers | Inputs only | | 8.7 | 26 | |
| Four different skills | Nothing by design | | 8.8 | 25 | |
| The same sum on different inputs | The operation | | about 25 (4.7 when the separate networks are given the same wide input) | | |

The coordinator's rerun on ten other seeds: nested 0.79, below 1 on 10 of
10; different operations 4.60, below 1 on 0 of 10.

- **Order matters for nested tasks**: hardest first costs 1.28 and 1.63.
- **A second task of a skill is not cheaper than the first** once other
  skills have come in between; it was dearer (5.6, 71 and 187 times its
  cost alone for the first, second and third).
- **No cheap test predicted the cost.** How far a new task's loss falls in
  its first 20 steps did not predict the ratio (rank correlation -0.2).
- **What the neurons show.** In the nested family each task relies on 6.5%
  of the hidden neurons, and tasks overlap far more than chance (0.36
  against 0.02). With different operations each task relies on 86% of the
  neurons: everything is entangled with everything.

**What it means.** The milestone results (findings K1 and L4) are real but
narrow. They rest on nesting. Where tasks merely share inputs, or an
operation, or nothing, the one network pays for keeping old tasks right,
and that bill grows faster than the number of tasks. Set beside finding L5
(a gated network costs 1.2 times separate networks whatever the tasks, and
freezing the neurons old tasks use keeps them with no lessons), the next
step is plain: a learner that **reuses neurons where a new task builds on
old ones and takes fresh, protected neurons where it does not**. Neither
pure sharing nor pure separation is right.

**How sure.** High for the direction (10 of 10 runs per family, and the
coordinator's). The size of the large ratios depends on this learner and
was tuned on four seeds. Gated learners and product neurons were not tried.

### L7. Negative, about method again. With four runs per design, drawing the move at random for only 4 moves looks a little better at 3,000 games, but not beyond chance, and the edge is gone at 6,000.

**Evidence.** Level on the solver ladder at 3,000 games, four runs each.

| Random draw of the move for the first | Four runs | Median |
|---|---|---|
| 4 moves | 0.250, 0.148, 0.162, 0.198 | 0.180 |
| 12 moves (the default) | 0.219, 0.097, 0.132, 0.077 | 0.115 |
| 42 moves (the whole game) | 0.109, 0.128, 0.109, 0.113 | 0.111 |

The chance of a gap this large between 4 and 12 moves arising by luck is
about 1 in 10. At 6,000 games the four default runs scored 0.274 to 0.387
and the two 4-move runs 0.301 and 0.412. No yardstick was found that is
both steadier than the solver ladder and trustworthy: a new one built from
500 solved positions ranked the designs the other way round. All 338 tests
pass.

**What it means.** Drawing at random for the whole game, the project
owner's suggestion, is not better and may be worse. Drawing for fewer moves
may help early and does not last. A design that looked 0.12 ahead on one
run was 0.065 ahead on four. These sweeps cost a third of the machine for a
round and have now twice returned "cannot tell", so Connect Four sweeps are
paused until there is a specific question that four or more runs per
design can answer.

**How sure.** Fairly sure single runs mislead and that the whole-game draw
is not better. Not sure the 4-move draw helps.

## M. Round eight (in progress, 2026-12-13)

### M1. Positive. One network learns the small language of arithmetic by reading one symbol at a time. A short window of recent symbols costs almost nothing extra; memory kept in hidden neurons costs five to seven times more.

**What was done.** In rounds six and seven every symbol of a sentence sat
at its own fixed input. The agent `stream` gave the network one symbol at a
time and asked for the next, as a language model works. That cannot be done
without remembering earlier symbols, so delayed connections were allowed: a
delayed connection carries a value from an earlier step. It compared three
kinds of memory on the 235 sentences of round seven. Ten runs each.

**Evidence.** "Learned" means the last symbol of every training sentence is
right.

| Kind of memory | Hidden neurons | Learned | Compute against fixed positions |
|---|---|---|---|
| Every symbol at a fixed input (round seven) | 24 | 10 of 10 | 1 |
| The inputs of the last 4 symbols, no hidden memory | 24 | 10 of 10 | 1.14 |
| Every hidden neuron reads all hidden neurons' last values | 16 | 10 of 10 | 5.4 |
| Each hidden neuron reads only its own last value | 64 | 10 of 10 | 6.5 |
| The inputs of the last 3 symbols | 64 | 0 of 10 | |
| No memory | 64 | 0 of 10 | |

The coordinator's rerun on five other seeds: the 4-symbol window learned on
5 of 5 at 1.00 times fixed positions; the two hidden memories at 5.0 and
7.2 times; no memory and the 3-symbol window on 0 of 5.

- **Predicting every next symbol works.** The window networks reach the
  best possible loss at positions that cannot be known in advance, and get
  0.999 to 1.000 of the positions that can be known.
- **Reading as a stream does not change what is answered unseen.** With
  room: 0.03 of held-back sums. Squeezed to 4 hidden neurons: 0.28 for the
  window, 0.49 for hidden memory (weak: six of ten runs learned).
- **Longer sentences are not answered.** After two-term sums, a stream can
  be shown `a + b + c = d` with no new inputs, but it answered none, and
  learned them no faster.
- **A growth rule adds memory where it is needed.** Starting with no
  delayed connections, 81% of what it added when learning stalled were
  delays, and the first addition was a delay on 10 of 10 runs. But it built
  the costly hidden memory, not the cheap window, and cost about 84 times
  fixed positions.

**What it means.** Next-symbol prediction is now one of the tasks this
system can do, on a toy language. Two things for the design. First, the
cheap form of memory here is to keep recent inputs, which is what a
language model's context is; memory inside neurons, as in older recurrent
networks, cost far more for the same result. This bears out the project
owner's caution about recurrence. Second, remembering does not by itself
produce rules: the network still memorises when it has room.

**How sure.** High for the costs and for which memories fail. Low for the
hidden memory's held-back advantage. The code is private (the shared
network's stream code was too slow at these sizes). Everything is tiny.

### M2. Partly positive. Growing a network from one neuron, with weight decay, and stopping at the first size that fits makes it answer far more questions it has not seen, where a rule is within its reach. Where no rule is within reach, no amount of squeezing helps.

**What was done.** The agent `squeeze` tested, on purpose, a hint from
round seven: that the network doing the least work may also be the one
that answers unseen questions. It took four kinds of task, held back a
third of the questions of each, and measured the share of held-back
questions answered right at the moment every training question is right.
Weight decay is a small pull of every weight toward zero at each step.
Ten runs each; nine registered experiments.

**Evidence.**

| Task | Large network (20 hidden neurons) | Grown from one neuron with weight decay, stopped at the first fit | A simple rule a person might use |
|---|---|---|---|
| Sums and differences, digits 0 to 7 | 0.03 to 0.05 | 0.35 to 0.46, with 2 to 3 hidden neurons | "a + b equals b + a": 0.38 to 0.46. Knowing arithmetic: 1.00 |
| The same, coordinator's ten other seeds | 0.02 | 0.28; 0.44 with stronger decay; 0.52 when waiting longer before adding a neuron | |
| Comparisons (less, equal, greater) | 0.75 to 0.79 | 0.90 to 0.94, with 1 hidden neuron | |
| The same, coordinator's seeds | 0.77 | 0.92 | |
| Calculator, operator-and-number pairings held back | 0.14 to 0.28 at every size | no better | always the commonest answer: 0.24 |
| Pointer task, plain network | 0.00 to 0.04 at every size | no better | |
| Pointer task, softmax group | 0.97 to 1.00 at every size | | |

- **It is the way of growing, not the size alone.** A network fixed at 3
  or 4 hidden neurons from the start mostly failed to fit at all, and one
  fixed at 6 answered 0.08. Starting small and adding a neuron only when
  learning stalls is what found the small solution.
- **Squeezing a network that is already large does nothing.** Weight decay
  or a cost on activity on 20 neurons changed nothing: the network is right
  on its training questions within tens of steps, before any pressure can
  act.
- **Waiting longer before adding a neuron helps**: 0.56 on sums with a wait
  of 1,000 steps instead of 200, at about twice the training steps.
- **Removing connections after training** cut work 3 to 12 times with
  held-back accuracy unchanged.
- **Training on long after the fit** raised held-back sums only slowly,
  from 0.04 to 0.14 over 40,000 steps, at about 700 times the work. There
  was no sudden late jump.

**What it means.** Minimising work is more than thrift. Where a task has a
rule a small network can hold, growing from nothing under a pull toward
small weights finds a network that answers ten times more unseen
questions than one given room. That is an argument for building networks
up, as this project does, over shrinking them down. But it only goes as
far as the building blocks reach: on the calculator and the pointer task
no size or pressure helped, and what answered unseen pointer questions
was a different part, the softmax group (finding K5). So two things are
needed for rules: the right parts, and the least of them.

**For the growth rules.** Grow with weight decay on. Wait before adding.
Stop at the first size that fits. Shrink afterwards only to save work.

**How sure.** High for sums (forty runs on four sets of seeds, the same
direction every time, though the size of the gain ranges from 0.28 to
0.52). Medium to high for comparisons. Medium for the calculator, whose
held-back set has only 16 questions. A run that never fitted was scored as
-1 in three of the agent's experiments, which distorts their medians; the
figures above use only runs that fitted.

### M3. Positive. A first ladder of hearing tasks is learned from sound made by code. Counting beeps and judging speed join the number tasks with no labelled pairs. For the first time, easier tasks first made a harder task quicker to learn.

**What was done.** The agent `hearing` started the second sense. Clips are
one second of pure tones made by code, with varied loudness, pitch, timing
and a little noise. It built five first rungs, then counting beeps, then
speed, then joined these to the number tasks and to the line pictures of
round six. Four runs each; eight registered experiments. The counting body
adds up local sound events over time, which the agent chose; so counting
is partly built in.

**Evidence.**

| Task | Training clips needed for 99% on unseen clips |
|---|---|
| High or low | 50 |
| Rising or falling | 100 |
| Sound or silence; loud or soft; one tone or two | 400 each |

| Test | Result |
|---|---|
| Exact count of 1 to 7 beeps, from 100 and 300 clips | 90.9%, 99.4% |
| A count of 6 never shown in training, answer as one number | 99.9% exact (2.0% with one output per count) |
| "Which clip is faster", a speed reader in front of a part that knows "less" on numbers, no labelled pairs | 97.9% |
| The same learned from 200 labelled pairs; from 2,000 | 83.9%; 97.3% |
| A count as a number, as beeps and as lines: does hidden activity for a count in one channel pick out the same count in another? | 36 to 39%, against 30 to 31% for three separate networks; inside the spread between runs |
| The same tune moved up in pitch, never taught as "the same" | called the same 0.2% of the time |
| Steps for counting to reach 85%, from 150 clips: after the five rungs; from nothing; after rungs with shuffled answers | 200; 550; 500 |
| The same, coordinator's four other seeds | 200; 300 to 500; 500 to 700 |

**What it means.**

- **A second sense joins the same number code.** Speed and count from
  sound fed the "less" task with no labelled pairs, as counting lines did
  for seeing (finding K6). The pattern now holds in two senses: a new
  reader that speaks an existing code gets that code's skills for free.
- **Easier tasks first helped, for the first time.** After the five
  rungs, counting needed 200 steps against 300 to 550 from nothing, and
  the shuffled control shows it is not just a warm start. Three rounds of
  seeing found no such gain. The honest total is still a loss here:
  teaching the rungs took 800 steps to save about 350. It would pay only
  if the rungs are used by several later tasks.
- **A shared meaning across senses is weak.** Above separate networks by
  six points, which is inside the run-to-run spread. The measure also
  flatters any ordered code.
- **Hearing a moved tune as the same tune did not arise.** It had to be
  taught, or designed in.

**How sure.** High for the rungs and counting. Moderate for the ladder
result (six runs, a three-seed recheck and the coordinator's four). The
sounds are pure tones with gaps between classes by design.

### M4. A correction to the milestone on the whole ladder. Against separate networks built from the same kind of neuron, one network is clearly cheaper (about 0.65 times). If the separate networks may use product neurons, they become as cheap as the one network, and it is about even.

**What was done.** The agent `deepladder` asked whether two layers of
product neurons would push the whole task ladder clearly below separate
networks. It let both sides use adding neurons or product neurons, in one
or two layers, and tuned both sides.

**Evidence.** Compute of one network over the compute of 16 separate
networks, all 16 tasks right on every run.

| Shared network | Separate networks | Agent, 30 seeds | Coordinator, 20 other seeds |
|---|---|---|---|
| One layer of 80 adding neurons, tuned more widely than in round seven | Adding neurons only (round seven's tuned bill) | 0.68, below 1 on 30 of 30 | 0.62, below 1 on 20 of 20 |
| The same | Product neurons and two layers allowed | 0.95, below 1 on 22 of 30 | 1.01, below 1 on 10 of 20 |
| Two layers, with product neurons | Product neurons and two layers allowed | 2.3 to 4.7 | not rerun |

- **Product neurons cut the separate bill** to 0.85 of its adding-only
  figure (0.65 on the coordinator's seeds), because B2 to B4 alone are much
  cheaper with them (finding L2).
- **Product neurons did not help the shared network.** They are cheap in
  networks of 16 to 32 neurons; the shared network must be larger to hold
  16 tasks, and the second layer then costs more than it saves.
- **Better tuning of the shared side** (80 neurons, a learning rate of
  0.07, lessons on up to three slipped tasks) lowered its bill, which is
  why the like-for-like ratio is 0.62 to 0.68 and not round seven's 0.85.
- **Where the saving comes from:** B3 costs 0.40 times its cost alone when
  taught in sequence; B2 0.85 times; B4 1.07 times. Nearly every neuron B2
  needs is also needed by B3 and B4.
- **Answering afterwards costs more on the one network**: 1.2 to 1.9 times
  the multiplications per bracket question, and 7 to 9 times per question
  of a small task. The saving is in training.

**What it means.** Finding L4 stands in its own terms and is stronger than
reported: with the same building blocks on both sides, teaching 16 tasks
in sequence on one network takes about two thirds of the compute. But a
better building block for the separate networks wipes out the gap. So the
claim to make is the careful one: **sharing saves about a third of the
training compute for a given kind of neuron on these nested tasks; it has
not yet beaten the best separate networks that can be built.** The open
step is a shared network that can use product neurons without paying for a
large second layer, for example product neurons added only where a task
needs them.

**How sure.** Fairly sure of both rows: fifty runs on five sets of seeds.
Single runs range from 0.41 to 1.5.

### M5. Positive, partly found and partly designed. A hard gate lets a network discover for itself which inputs its shape output should ignore, and it then names shape-and-colour pairs never shown. Binding two unseen pairs in one picture works once both the locator and the colour reader are kept apart.

**What was done.** In round seven a person removed colour from the shape
output's picture. The agent `binding` tried pressures that might make the
network do that for itself, on the same pictures (one object, four shapes,
four colours, some pairs never shown). The input was split into a
brightness plane and two colour planes, which is a designed choice. Four
runs each.

**Evidence.** Never-shown pairs with shape and colour both right, 12 of 16
pairs shown.

| Method | Both right | Designed or found |
|---|---|---|
| Both outputs read the whole picture | 0.2% | |
| Colour removed from the shape output's picture | 88.5% | designed |
| A hard gate on each input plane of the shape output, with a cost on open gates | 82.8% (76 to 87) | which planes to close was found |
| The shape output's training pictures recoloured at random | 74.1% | designed |
| A soft gate; a squeezed shape path; a penalty for hidden activity that predicts colour | 1.0%; 2.5%; 9.2% | |

The coordinator's rerun of the hard gate on another seed: 83.3% and 86.7%
at two gate costs, against 0.1% for the plain network.

- **Only gates that close fully work.** A soft gate that fell to 0.02 was
  scaled back up by the next layer. A hard gate, which is exactly 0 or 1,
  closed both colour planes on 3 of 4 runs.
- **Squeezing did not find this separation.** This is a limit on finding
  M2: a small network still took the colour shortcut.
- **The designed separation needs few pairs**: 80% with 6 of 36 pairs
  shown. Random recolouring needs most pairs shown.
- **Two objects, both never-shown pairs**, "what colour is the triangle?":
  4.6% for the plain network; 62.3% when only the locator cannot see
  colour; 96.2 to 99.5% when in addition the colour is read from the
  pixels and not through the shared body.
- **A third property, size**: 85 to 92% of never-shown triples right,
  against 0.0% for one output per combination, with 10 answer neurons
  against 32.

**What it means.** The hard gate is the one building block so far that
found a useful structure by itself: given a cost on open gates, the shape
output stopped reading colour, and combinations never shown could then be
named. It is the same block that made silence free (finding L5) and that
let one output serve opposite tasks (finding D5). What a person still
chose was how the input is divided into planes; the gate chose among
them. Recognising an object as a combination of known properties works,
and its cost grows with the number of properties, not the number of
combinations.

**How sure.** High on these synthetic pictures for the hard gate, the
designed separation and the failures. The hard gate's success varies with
its cost setting (40 to 84% at a lower cost). Nobody knows yet whether a
gate would find colour where colour does not arrive on its own planes.

### M6. Mixed. Three ways of putting a new task on one network each win on one kind of task, and no simple rule yet picks the right one. Fresh, protected neurons keep unrelated tasks at about the cost of separate networks, flat as tasks are added.

**What was done.** The agent `decide` built one learner that can treat a
new task in three ways, and measured each on the task families of round
seven plus a new chain of eight tasks in which each task's answer is
computed from the one before. Ratios are compute over separately tuned
networks, ten seeds, every task right on every run unless said.

| Way of adding a new task | What it does |
|---|---|
| Share everything | Weights left open, lessons on old tasks (rounds six and seven) |
| Fresh and protected | The task gets new neurons; neurons of old tasks are frozen and not read |
| Read old answers | The task reads the frozen answer neurons of old tasks, and gets new neurons only if that is not enough |

**Evidence.**

| Family | Share everything | Fresh and protected | Read old answers |
|---|---|---|---|
| Different operations on the same numbers, 8 tasks | 18 | 0.67 | 1.17 to 3.1 |
| The same, 16 tasks | 69 | 0.73 | |
| Mixed (bracket tasks among number and logic tasks), 8 tasks | | 0.75 | 1.45 |
| Chain of eight nested tasks | failed on 5 of 5 runs | 1.91 | 0.18 |
| Nested bracket tasks B1 to B4 | 0.83 | 0.67 | 2.7 |

The coordinator's rerun on five other seeds: chain, read old answers 0.18
and fresh 2.08; different operations at 8 tasks, fresh 0.69, read old
answers 1.44 to 3.08, share everything 19.

- **Fresh and protected is flat as tasks are added**: 0.61, 0.68, 0.67 and
  0.73 at 2, 4, 8 and 16 different operations. It needs no lessons.
- **Read the 0.6 to 0.8 with care.** By construction this learner is
  separate networks kept in one place, so it should cost about 1. About a
  third of its saving comes from a short warm-up that the separate
  networks were not given. The fair reading is "about even", not "cheaper".
- **Reading old answers is very cheap where each task builds on the last**
  (0.18 on the chain), and costly where it does not.
- **No rule chose well.** A short trial of each option could not tell the
  chain from unrelated tasks: the rule reused on both about as readily. Its
  cost also rose with the number of tasks, because each trial runs every
  old network.
- **Freezing beat lessons** in this learner on every family: lessons with
  open weights cost 2.4 to 56 times and failed outright on the chain.

**What it means.** The two halves of the wanted learner now exist. For
tasks with nothing in common, protected fresh neurons hold the cost level
with separate networks however many tasks are added, which removes the
blow-up of finding L6. For tasks that build on earlier ones, reusing is
far cheaper. What is missing is the choice between them. A short trial is
not a good enough signal. The hard gate of finding M5, which learned by
itself which inputs to ignore, is the obvious candidate: let a new task
read old neurons through gates that cost something to keep open.

On freezing against open weights, which the project owner wants settled by
evidence: for unrelated tasks freezing wins clearly (this finding and
M7). For the nested bracket tasks open weights win (findings K1 and M4).

**How sure.** High for the direction in each cell. The size of the
fresh-and-protected saving is not to be trusted, for the reason given. The
separate networks' size search stopped at 64 neurons, where the largest
tasks sit.

### M7. Negative, with the cause found. With weights left open, the cost of keeping old tasks right grows faster than the number of tasks because old tasks slip again and again. The best recipe cut the bill four times and it still rises.

**What was done.** The agent `scaling` took apart the bill for teaching 16
different operations on the same two numbers to one network with weights
left open, which costs 57 times separate networks, and tried to make it
flat.

**Evidence.**

- **The cause is slipping.** A slip is a test finding that an old task,
  right at the last test, is no longer right. In the fourth stage old
  tasks slipped about 8 times; in the sixteenth about 100 times. The
  sixteenth task needed 5.9 times the steps it needs alone.
- **The bill at 16 tasks**: 57% lessons on old tasks, 30% the new task,
  13% tests. From 4 to 16 tasks the separate bill grew 2.8 times, lessons
  40 times and tests 98 times.
- **What failed**: rarer or sampled tests; lessons only on the questions
  an old task gets wrong; a larger network; ReLU neurons; a smaller
  learning rate or a penalty on weights old tasks rely on.
- **What worked**: every step trains the new task together with a fixed
  pool of 256 questions drawn from old tasks; tests rotate over a few old
  tasks; the network starts small and grows.

| Tasks | Lessons on the two weakest old tasks | Pool of old questions | Pool, and the network grown from 8 neurons |
|---|---|---|---|
| 4 | 4.2 | 2.9 | 2.1 |
| 8 | 15.3 | 8.5 | 6.5 |
| 16 | 57.6 | 18.7 | 13.4 |

The coordinator's rerun at 16 tasks on five other seeds: 59, 17 and 13.

- **It does not carry over.** On the whole task ladder the pooled recipe
  costs 1.20 where the old one costs 0.73; on four different skills 9.97
  against 6.16. It helps where old tasks conflict and wastes lessons where
  they do not.

**What it means.** Open weights are not a way to hold many unrelated tasks
in one small network: each new task disturbs the old ones, and the more
there are, the more there is to disturb. Mixing old questions into every
step is the best that was found and is still 13 times separate networks
at 16 tasks and rising. Together with finding M6 this answers the project
owner's question about freezing for now: open weights where a new task
builds on old ones, protection where it does not.

**How sure.** High for the direction and rough sizes on this family (the
order of the three recipes held on all 15 seeds tried). Sizes were tuned
for the first recipe only. One family of tasks.

## N. Round nine (in progress, 2026-12-13)

### N1. Mixed. Attention over the recent symbols does not let the network answer longer sums it was never shown. Given a few examples of longer sums, it picks them up about three times better than a network without attention.

**What we wanted to know, and why.** The project owner asked whether this
road can lead to the attention used in language models. In round eight a
network read small arithmetic sentences one symbol at a time, keeping the
last few symbols in view (a "window"). Trained on two-number sums such as
`3 + 4 = 7`, it answered no three-number sums such as `3 + 4 + 2 = 9`. The
guess was that attention would fix this. Attention here means: for each
earlier symbol in the window the network computes a score, turns the
scores into shares that add up to one (a softmax group), and takes in the
earlier symbols in those shares. The same small scoring circuit is used
for every position.

**What was done.** The agent `attend` built that attention step by hand
(so it was designed, not found), checked its gradient, and compared it
with the plain window network on the same sentences. Ten runs each, where
a run is one training from one random start.

**Evidence.**

| Test | Plain window | With attention |
|---|---|---|
| Three-number sums answered right when none were ever shown, after training on two-number sums | 0.09 | 0.07 (always giving the commonest answer scores 0.094) |
| Three-number sums answered right when one in eight was shown, after first learning two-number sums | 0.14 | 0.37 |
| The same, coordinator's rerun from four other random starts | 0.13 | 0.41 |
| The same with attention but a separate scoring circuit for each position (coordinator's rerun) | | 0.19 |
| Two-number sums held back from training | 0.03 to 0.12 | 0.19 |
| Compute to learn the five kinds of sentence, against round seven's network with every symbol at a fixed input | 1.07 times | 3.0 times |

- **Where the attention goes.** When predicting the answer to a sum, each
  attention head puts about two thirds of its share on one position, and
  the two number positions together get about 0.69 of a head's share. So
  it does look at the numbers.
- **A growth rule did not choose attention.** Offered an ordinary neuron or
  an attention head when learning stalled, the rule picked a head 61% of
  the time, the same as a coin did, and ordinary neurons alone were
  cheaper.
- **Reusing one scoring circuit at every position.** The agent could not
  show it mattered. The coordinator's rerun suggests it does for longer
  sums: 0.41 with one shared circuit against 0.19 with separate ones.

**What it means.** Attention as built here is a better learner of longer
sentences, not a way to answer them unseen. Nothing in training on
two-number sums tells the network what a third number means, so it has to
be shown some, and then attention needs far fewer. It costs three times
the compute on sentences this short, where a window is enough. To the
owner's question: the building blocks of attention can be written in this
project's terms and they work, but on this toy language they have not yet
earned their cost, and a rule scored on work does not pick them.

**How sure.** High that no longer sums are answered unseen. Medium to high
for the gain with a few examples (two sets of random starts and the
coordinator's). Low for anything about reuse. Everything is tiny: symbols
are lists of four numbers and windows hold four to six symbols.

### N2. Negative. Letting a new task read old neurons through switches that cost something to leave on does not make the reuse-or-not choice. No single cost works for both nested and unrelated tasks.

**What we wanted to know, and why.** A new task can be added to a network
that already holds old tasks in two useful ways. It can read what old
neurons compute, which is very cheap when the new task builds on old ones
(0.18 times a separate network on a chain of nested tasks). Or it can
ignore them and use fresh neurons, which costs about the same as a
separate network whatever the task. The missing piece is choosing between
them without being told what kind of task it is. In round eight a hard
gate (a switch that is exactly on or off) with a small cost for each gate
left on learned by itself which inputs to ignore (finding M5). The guess
was that the same trick would make this choice.

**What was done.** The agent `gatedreuse` gave each new task 16 fresh
neurons and let it read the frozen neurons of old tasks, each through one
hard gate. Every gate left on adds a cost to the loss. Gates are decided
in a short warm-up, and a closed gate is then never computed. Ratios are
compute against separately tuned networks, medians over ten runs (a run is
one training from one random start).

**Evidence.**

| Cost for each gate left on | Chain of nested tasks | Eight different operations on the same numbers |
|---|---|---|
| Small (0.002) | 0.69 | 1.95 |
| Large (0.03) | 2.14 | 1.00 |
| For comparison, the best fixed way for that family | 0.18 (always read old answers) | 0.67 (always fresh neurons) |

The coordinator's rerun from five other random starts gave the same
picture: different operations 1.7 to 2.0 at the small cost and 0.95 to
1.03 at the large one.

- **No setting was below 1 on every family.** With a small cost the gates
  stay open on unrelated tasks and waste compute. With a large cost they
  close on the chain, where they were needed.
- **The gates do lean the right way, but not enough.** At the small cost a
  larger share of old answer neurons stayed open on the chain (0.36) than
  on unrelated tasks (0.21).
- **Putting a cost on the fresh neurons as well** took the chain to 0.35
  on all ten runs, with nobody saying which tasks are nested (the
  coordinator's rerun: 0.29 and 0.36). But it made unrelated tasks cost
  7.5 times, because deciding costs as much as learning a cheap task.
- **Reading old hidden neurons, not just old answers, did not help the
  bracket tasks**: 1.93 against 0.80.

**What it means.** The choice between reusing and starting fresh is still
unsolved, and this was the most promising idea for it. The difficulty is
now clearer: the test of whether old neurons are useful costs about as
much as simply learning a small task from nothing, so on cheap unrelated
tasks any honest test is a loss. A choice that pays will have to be
nearly free, for example made from something already known about the task
before any training, such as its instruction or which inputs it uses.

**How sure.** High for the direction in each cell and that none of the
three costs works everywhere. Lower that no design could: variants were
tried on three tuning seeds only.

### N3. Mixed. One growth rule, offered four kinds of part and told nothing about the task, picked the right part on the selection task and the calculator. It picked the wrong one where a shortcut was available.

**What we wanted to know, and why.** Different tasks have turned out to
need different building blocks: ordinary adding neurons for sums, product
neurons (which multiply two sums) for the calculator, a softmax group (a
group of neurons whose outputs are shares adding up to one) for selection,
a hard gate for ignoring inputs. Until now a person found these one task
at a time. The question was whether one rule could.

**What was done.** The agent `parts` wrote one rule. When learning stalls,
it tries each kind of part for 150 steps, keeps the one whose loss fell
most per unit of work, and stops at the first network that gets every
training question right. It ran on five tasks, each with a third of its
questions held back for testing only. Ten runs each. The softmax group was
told which inputs are the items to choose among, which is a designed
help.

**Evidence.** "Unseen" is the share of held-back questions answered right.

| Task | Part the rule chose | Unseen, the rule's network | Unseen, adding neurons only | Unseen, always the commonest answer |
|---|---|---|---|---|
| Pointer (pick the item pointed at) | softmax group, 10 of 10 runs | 0.98 | 0.00 | 0.25 |
| Calculator | product neurons, 10 of 10 | 0.21 | about the same | 0.24 |
| Sums | product and gated neurons | 0.54 | 0.50 | |
| Comparisons | product and gated neurons | 0.90 | 0.94 | |
| Shape and colour, some pairs never shown | product neurons, 10 of 10 | 0.53 | 0.91 (a hard gate: 0.93) | |

The coordinator's rerun from eight other random starts: pointer, softmax
group on 8 of 8 with 1.00 unseen; calculator, product neurons with 0.23
unseen; shape and colour, product neurons on 8 of 8 with 0.56 unseen
against 0.80 for adding neurons only.

- **Why it failed on shape and colour.** The product neuron fits the
  training questions fastest, and it does so by using the shortcut (colour
  as a hint for shape). A rule scored only on how fast training loss falls
  cannot see that.
- **Checking on questions set aside helps a little.** Scoring trials
  partly on a small slice of training questions not trained on raised
  shape and colour from 0.43 to 0.64, against 0.77 for a hard gate at the
  same training size. One question set aside out of 21 was enough.
- **Two layers.** Allowed to place parts in a second layer, the rule
  learned the three-term bracket task on 13 of 15 runs against 7 of 15,
  and nearly all the second-layer parts it chose were product neurons.

**What it means.** A rule can choose building blocks, which moves this
from "a person tries parts" toward "the network grows what it needs". But
"fits fastest" is the wrong test wherever the fastest fit is a shortcut.
The rule needs to be judged on questions it has not trained on, and even
then it only partly recovers. On the calculator no part answers unseen
pairings, so the right part there is still unknown.

**How sure.** High for the pointer and calculator choices and for the
wrong choice on shape and colour (25 runs on three sets of random starts,
and the coordinator's 8). Moderate that the checking slice helps. Five
tasks are five examples, not five families.

### N4. Mixed, and a second correction to the milestone. A changeable copy of old neurons keeps the saving in training steps and protects old tasks, but costs far too much. And against the cheapest separate networks we now know how to train, the shared network is not cheaper at all.

**What we wanted to know, and why.** On the nested bracket tasks (B1 to
B4, where each task contains the one before), leaving weights open lets an
earlier task shorten the training of a later one. But open weights damage
old tasks, which then need practice ("lessons"). The idea: give the new
task its own copy of the old neurons, which it may change, and keep the
originals locked. The new task starts from what was learned, and old tasks
cannot be damaged. The price is memory, since neurons are duplicated.

**What was done.** The agent `copyadapt` compared five ways of teaching
B1 to B4 on one network, from ten random starts each, against separate
networks that were given every trick the shared learner had: each
separate network is grown from small, with a short warm-up on a few
questions. That is a stronger, cheaper set of separate networks than the
fixed-size ones used in rounds six to eight.

**Evidence.** Steps are training steps needed for the third bracket task,
B3. The last two columns are against the separate networks.

| Way of adding each new task | Steps to learn B3 | Compute | Memory |
|---|---|---|---|
| Separate networks, grown, with warm-up | 475 | 1 | 1 |
| Weights left open, with lessons on old tasks (the milestone recipe) | 80 | 2.0 times | 1.3 times |
| Read old neurons, locked | 235 | | |
| A changeable copy of all old neurons | 160 | 10.0 times | 7.4 times |
| A changeable copy of only the neurons the nearest old task relies on | 410 to 470 | 1.46 to 2.2 times | 1.36 to 1.6 times |

The coordinator's rerun from five other random starts: B3 in 70 steps with
open weights, 160 with a full copy and 525 for a separate network; open
weights at 2.55 times the compute of separate networks, the full copy at
11.6 times. All tasks right on every run.

- **The copy does what was hoped, in steps.** B3 is learned in a third of
  the steps of a separate network, old tasks stay exactly right, and no
  lessons are needed. With the earlier tasks taught on shuffled answers
  the gain vanishes (485 steps), so it is real reuse.
- **It costs far too much.** Every step runs a network many times larger.
  Copying less removes the cost and the gain together.
- **On unrelated tasks** a copy does nothing or slight harm, and choosing
  what to copy grows with the number of tasks (2.5, 4.8 and 14.7 times at
  4, 8 and 16 tasks).

**The correction to the milestone.** Findings K1, L4 and M4 reported one
network at 0.65 to 0.85 times the compute of separate networks. Those
separate networks had a fixed size, tuned per task. This round's separate
networks are grown from small with a warm-up, which makes them about half
the cost, and against them the same open-weights recipe costs 2.0 to 2.55
times as much on B1 to B4. Measured the old way on the same random starts
it is still 0.81. So the state of the milestone is:

| Separate networks used for comparison | One shared network costs |
|---|---|
| Fixed size, tuned per task, ordinary neurons | 0.62 to 0.85 times (reached) |
| The same, allowed product neurons | about 1 (even) |
| Grown from small with a warm-up | 2.0 to 2.55 times on B1 to B4 (not reached) |

What survives every version is the saving in training steps: on one
network the later bracket tasks need a fifth to a third of the steps. What
does not survive is the cost per step, because the shared network is
larger and also pays for lessons and tests. Each time we have learned to
train a single task more cheaply, the separate networks benefited and the
shared network did not.

**What it means.** The honest position is that sharing reliably saves
steps on nested tasks and does not yet save compute against the best
separate networks. The obvious next step is to give the shared network
the same tricks: grow it from small as tasks arrive, with a warm-up,
instead of fixing a large size at the start.

**How sure.** High for the ordering of the five ways and for the 2.0 to
2.55 figure in this way of counting (fifteen runs on two sets of random
starts and the coordinator's five). The two ways of counting compute
(round eight's and this round's) charge slightly different things, so the
three rows of the table above are not exactly comparable, but the
direction is not in doubt.

### N5. Positive. A small network learns to predict a tiny physical world, and a learner that plans inside that prediction needs about twenty times fewer attempts in the real world than one that learns by trial and error. New tasks in the same world then need almost no attempts at all.

**What we wanted to know, and why.** The project owner wants the system to
build a model of how the world works, so that learning a new skill is
"more about choosing actions with known consequences" than about trying
things at random. Nothing had been done on this. This is the first step.

**What was done.** The agent `world` built the smallest world with real
motion: a ball on a line of 16 positions, with a whole-number speed from
-3 to +3, that bounces off the ends. At each moment the ball can be pushed
left, pushed right or left alone. Everything is whole numbers, so every
answer is exact. It then did two things.

1. **Prediction.** A network was taught to say where the ball will be and
   how fast it will be going at the next moment, in three stages of
   difficulty: steady movement; with bounces; with pushes. The network was
   grown from one neuron. A third of the situations were held back from
   training.
2. **Control.** The task is to bring the ball to position 11 and stop it
   there, from any start. Three learners: (a) trial and error with a table
   of what worked, and no model; (b) a learner that first watches the
   world under random pushes, learns the predictor from that, and then
   plans by trying pushes inside the predictor; (c) a planner given the
   true rules, as the best possible.

Ten runs each, where a run is one training from one random start.

**Evidence.**

| Measure | Trial and error with a table | Plans inside its learned predictor |
|---|---|---|
| Moves made in the real world before the task is solved from every start | 2,660 | 150 |
| The same, coordinator's rerun from four other random starts | 3,120 | 100 |
| Moves in the real world to learn a new task afterwards (a new target; arriving at a given speed; avoiding a position) | 2,000 to 2,400 each | 0, 0 and 12.5 (coordinator's rerun: 37.5 across the three) |
| Arithmetic done (multiplications and additions) | 26,000 | 490,000,000 |

- **The predictor is small and exact on what it was taught**: 3, 7 and
  10.5 hidden neurons for the three stages, every taught situation right
  on 10 of 10 runs.
- **Situations never shown**: about 70% right when the answer is given as
  one number for position and one for speed, and 8% when it is given as
  one output per possible value. This is the same lesson as counting
  (finding L3). Bounces never shown are almost never predicted (0 to 3%).
- **Earlier stages help later ones**: taught steady movement, then
  bounces, then pushes, the last stage needed 0.72 times the steps, and
  the network ended with 11 hidden neurons against 20.5 for three separate
  ones. A control with shuffled answers was slower than starting from
  nothing.
- **Looking several moves ahead** by feeding predictions back in is exact
  over taught situations, and falls to 48% exact at 8 moves ahead when a
  third of situations were never taught.
- **A plain record does nearly as well for the first task.** Simply
  remembering every move that was watched, with no network, solved the
  first task in 175 watched moves against 150. The network earned its
  place on the stricter test, finding the shortest plans: 10 of 10 runs
  against 1 of 10.

**What it means.** The owner's idea holds in the smallest world we could
build: a learner with a model of the world needs far fewer attempts, and a
new task in the same world needs almost none, because the world has not
changed, only the goal. Two honest limits. Most of the saving comes from
having any model to plan in, not from the network. And the saving is in
attempts, not in arithmetic: planning inside a network cost about
nineteen thousand times more computation than the table. Which of the two
matters depends on whether attempts in the real world are expensive. For
a robot they are; for a game on a computer they are not.

**How sure.** High for the gap in attempts and the opposite gap in
computation. Moderate for the stages helping each other. Low for accuracy
on situations never shown, which rests on few questions. The trial-and-
error learner was a table, not a network; a network learning from reward
was not tried.
