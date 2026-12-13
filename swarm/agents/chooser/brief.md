# Brief, round six: `chooser`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND6.md`,
then section 5 of `wiki/From skills to language.md`,
`wiki/The ladder climb.md`, `swarm/agents/ladder/handoff-round5.md`, and
`swarm/agents/combine/handoff.md`.
**Your name on the board:** `chooser`. **Your folders:**
`growing_networks/work/chooser/` and `swarm/agents/chooser/`. You may import
code from `growing_networks/work/ladder/` and
`growing_networks/work/brackets/`; do not change files there.
**Your processor core:** logical core 3 only. **Time:** 150 minutes.

## Background

Today the coordinator's code decides which task the network is taught next,
in a fixed order from easy to hard. The project owner wants the system to
want to learn: to ask for a problem "only a little harder than it can
solve", to feel something like frustration when it lacks capacity, and in
time to decide where its attention goes.

The coordinator's proposal is a rule, written like any other rule in this
project, called a **task chooser**. It reads how fast the loss on each
available task has been falling and picks the task where it is falling
fastest. A task already learned shows no progress. A task far too hard
shows none either. What is left is the task just within reach. Published
work calls this choosing by learning progress (from memory, not checked).

The frustration signal already exists: the growth rule adds a neuron when
the count of wrong answers has not fallen for a set number of steps.

## The question

> **Does a learner that chooses its own next task by learning progress
> learn every task of the task ladder with less total work than the fixed
> easy-to-hard order, and than a random order?**

## What to do, in order

1. **The setting.** One shared network, the 16 tasks of the task ladder (or
   the first 13, to B1, if the large bracket tasks do not fit your time;
   say which), weights left open, cross-entropy, Adam. All tasks are
   available from the start. At each step the chooser picks which task's
   questions to train on. A task is learned when every question is right.
2. **The choosers to compare.** (a) Fixed order, easy to hard, moving on
   when a task is learned. (b) Random task each step. (c) All tasks every
   step. (d) Learning progress: the fall in each task's loss over its last
   visits, with a small share of visits kept for trying each task so that
   progress can be measured. (e) Largest loss first, as a simple rival.
   (f) Hard to easy, as the control. Ten runs each.
3. **What to measure.** Total compute until every task is right on every
   question, counting the tests the chooser itself needs. The order in
   which tasks were in fact learned. How often an already-learned task had
   to be revisited.
4. **Does the chooser find the ladder?** Report the order (d) arrives at
   by itself, beside the hand-written order. If it matches, the ladder did
   not need to be given.
5. **The stall signal.** With a fixed size too small for all tasks, record
   when each chooser stalls and on which task. Then let the network add a
   neuron on a stall. Report the stall as the learner's own signal that it
   needs capacity: how early it fires and whether it fires on the right
   task.
6. **Write the chooser as a rule.** State precisely what it observes, what
   rule state it keeps, and what it changes, in the terms of
   `wiki/Formal definitions.md` sections 3 and 6. Post that as a proposal
   on the board.

## What to hand back

- A handoff at `swarm/agents/chooser/handoff.md` in full sentences, with a
  table of choosers against compute, tasks learned and revisits.
- Each experiment registered before it runs, with a prediction, and
  reported with a verdict.
- How sure you are, and one command under ten minutes that would most
  quickly show you wrong and accepts other seeds.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
