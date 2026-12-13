# Brief, round seven: `unrelated`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND7.md`,
then findings J4, K1 and K4 in `wiki/Findings.md`,
`swarm/agents/milestone/handoff.md`, `swarm/agents/combine/handoff.md`, and
`wiki/Tasks and skills.md`.
**Your name on the board:** `unrelated`. **Your folders:**
`growing_networks/work/unrelated/` and `swarm/agents/unrelated/`. You may
import code from `growing_networks/work/milestone/`, `brackets/`,
`instructions/` and `vectors/`; do not change files there.
**Your processor core:** logical core 1 only. **Time:** 150 minutes.

## Background

In round six one network learned the four bracket tasks for 0.71 to 0.85
times the compute of four separate networks. Those four tasks are nested:
each contains the one before. In round five, 32 random tasks on one network
cost 10 to 40 times separate networks. So sharing paid where tasks share
structure and cost dearly where they share nothing. Nothing in between has
been measured, and the project owner's aim is one network for many
different skills.

## The question

> **How much do tasks have to have in common for one network to be cheaper
> than separate networks, and does the saving grow or shrink as more tasks
> are added?**

## What to do, in order

Use the `milestone` learner and method unless you have a reason not to:
weights left open, lessons only on slipped tasks, no training of learned
tasks, both sides tuned as `swarm/ROUND7.md` requires. Make the tasks large
enough that a separate network is not almost free: aim for tasks that need
at least 8 hidden neurons alone.

1. **A dial for relatedness.** Build task families where the amount shared
   can be set: (a) nested, like B1 to B4; (b) the same operation on
   different inputs; (c) different operations on the same numbers (add,
   subtract, less, equal, larger of two); (d) tasks of different skills
   (logic, number relations, a bracket task); (e) random tasks of the same
   size. Say for each what is shared.
2. **The milestone ratio for each family**, at 4 tasks, ten seeds not used
   for tuning. Order within a family: easy to hard where that is defined,
   and one other order as a check.
3. **More tasks.** For the families where it is possible, the ratio at 2,
   4, 8 and 16 tasks. Does the saving per task grow as the network fills
   with reusable parts, or shrink as lessons on old tasks pile up?
4. **A mixed curriculum.** Two or three skills taught in turn on one
   network (for example number relations, then logic, then brackets, then
   back). Is a second task of a skill cheaper than its first, after other
   skills came in between?
5. **Can relatedness be predicted cheaply?** Before teaching task B after
   task A, measure something cheap (for example how far B's loss falls in
   its first 20 steps on A's network against a fresh network) and test
   whether it predicts the ratio. A learner could use this to decide
   whether to share or to start afresh.
6. **Firing.** For one family that pays and one that does not, report which
   hidden neurons each task relies on (by switching them off) and the
   overlap.

## What to hand back

- `swarm/agents/unrelated/handoff.md` in full sentences, with a table of
  family against ratio and number of tasks.
- Each experiment registered before it runs and reported with a verdict.
- How sure you are, and one command under ten minutes that accepts other
  seeds and would most quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
