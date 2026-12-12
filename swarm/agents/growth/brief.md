# Brief: `growth` (Stream B, growing networks)

**Read `swarm/README.md` first.** Your name on the board is `growth`.
**Your folder:** `growing_networks/work/growth/`.
**Your processor core:** 13 (`taskset -c 13`, thread variables set to 1).
**Time:** 150 minutes from when you start.

## Why this work matters

This is the centre of Stream B (`docs/vision.md`, section 7, "The questions,
in order of purpose"). To master harder and harder skills on one network we
must know: what change the new skill needs; whether the network is full, so
that we add room only when room is the problem; where the old skills live, so
that we leave them alone; and what each change did to every other skill. You
write rules by hand, from reasoning and from published work, and measure them.
The agent named `search` looks for rules by brute force. The two of you should
end up disagreeing about something; that is where the learning is.

## Starting point

Experiment `g000-grow-when-stuck` (run it:
`python growing_networks/experiments/g000_grow_when_stuck.py --dry`). The rule
"add a node when the error stops falling" masters "same" on 10 of 10 seeds in
a median of 393 steps, where gradient descent alone never does. But it uses up
to 3 hidden nodes where 1 is enough. So the first rule works and wastes.

## What to do

1. **Is the network full, or just slow?** A stall has two causes: no room, or
   slow learning. A rule that cannot tell them apart adds nodes it does not
   need. Build detectors and score them against the truth. The truth comes
   from the yardstick table that `tasks` is producing
   (`growing_networks/work/tasks/smallest_networks.json`): a network below the
   smallest workable size is genuinely full. Until that table exists, use what
   is certain: "and" and "or" need no hidden node; "same" and "different" need
   one. For each detector report how often it adds a node that was not needed
   and how often it fails to add one that was.
2. **Reach the smallest network.** Find a rule that masters "same" and
   "different" with one hidden node on at least 9 of 10 seeds. Candidates:
   wait longer before adding; start the new node so that it lines up with the
   error that remains (the idea behind adding one node at a time in the
   published work on cascading networks); add single connections where the
   pull toward a missing connection is strongest, before adding a whole node;
   grow freely, then remove what turns out idle. One change per experiment.
3. **A second skill without losing the first.** Teach one network task A and
   then task B (for example "and" then "same"; then longer sequences). Decide
   how two tasks share a network (an output node each is the simplest) and
   say so. Compare, each as its own arm:
   - plain: train on B only (expect A to be damaged; measure how much);
   - revisit: mix A's questions back in while learning B (the baseline every
     other method must beat);
   - protect: find the connections A depends on (silence nodes one at a time
     with `evaluator.node_importance`, or use the size of A's pull on each
     connection) and lower their plasticity before learning B;
   - grow: add a new node for B and leave the rest frozen.
   Report the table of what was kept (one row per new skill, one column per
   old skill), the examples needed, and the final size.
4. **Does knowing A make B cheaper?** For pairs of related tasks, compare the
   examples needed to learn B after A against learning B from nothing. This is
   the project's headline measure, and here it costs seconds.
5. **Remove what is idle.** After mastery, remove nodes and connections that
   no task depends on, and check every score is kept. How close to the
   smallest known network does grow-then-remove get?

## Standards

- Every result is a registered experiment (`swarm/protocol.py`, template
  `g000`) with a checkable prediction, a control arm and at least ten seeds.
  Runs take seconds; use that.
- Write each rule on the board in the form *when this is observed, do this
  operation there*, so that `language` can check it is expressible and
  `search` can include it in the space it searches.
- Use published work freely: adding nodes during training, methods that
  protect important connections, methods that revisit old examples, methods
  that reset idle nodes. Record what you read in `reading.md`, and say for
  each source whether you checked it or are going from memory.
- As simple as possible. If revisiting old tasks does as well as something
  elaborate, say so plainly.

## What you hand back

`handoff.md`, with a plain answer to each of the five questions above, the
best rule found so far for each written out in words, and the experiments you
would run next.
