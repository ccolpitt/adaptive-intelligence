# Brief, round four: `vectors`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md`, `swarm/ROUND4.md`,
then `wiki/Node vectors and steering.md` (your whole assignment comes from
it), `wiki/Formal definitions.md`, and `swarm/agents/growth/handoff-round3.md`.
**Your name on the board:** `vectors`. **Your folders:**
`growing_networks/work/vectors/` and `swarm/agents/vectors/`.
**Your processor core:** logical core 4 only. **Time:** 150 minutes.

## Background

The person has proposed a major hypothesis: **every node should carry a
vector that says what the node is for**, and that vector should guide where
the network grows and what it protects. The reasoning: when the network is
stuck on a task, knowing which nodes are involved in that skill, and which
belong to other skills, should say where a new node and its connections
ought to go.

Today the network grows blindly. A new node reads all the inputs and every
later task reads every node. Old tasks are protected by freezing whole
nodes for ever, which the person does not believe will scale, because
skills are unlimited and neurons are not.

The existing code for many tasks on one network is in
`growing_networks/work/growth/` (`r3lib.py`, `r3grow.py`,
`gr023_curve.py`). Build on it; do not change those files.

## What to do, in order

1. **Build the record.** Give every hidden node a vector with one
   coordinate per task. While a task is being trained, add to that task's
   coordinate the node's attribution (activation times the gradient of the
   loss with respect to the activation, in absolute value, averaged over
   the task's questions). It is free: the backward pass already computes
   it. Keep it as a running average.
2. **Experiment 1: does the cheap record tell the truth?** Compare it with
   the expensive test (switch the node off and see how far the task's
   accuracy falls) on networks holding 8 and 16 tasks. Report how often the
   two agree on which nodes matter to which task.
3. **Experiment 2: does growing by vector beat growing blindly?** When a
   task stalls and a node is added, compare three ways of wiring it, with
   everything else equal:
   - reads the inputs only (what we do now);
   - reads the inputs and every hidden node;
   - reads the inputs and the few hidden nodes most involved in tasks
     related to the one that is stuck (you must say how "related" is
     decided: for example, the tasks whose own nodes already have a large
     gradient on the stuck task).
   Compare tasks learned first, then work (compute and memory).
4. **Experiment 3: does protecting by vector beat freezing?** Instead of
   freezing a node outright, scale how easily it can change by how little
   *other* tasks lean on it, and scale each task's update to a node by how
   much that node matters to that task. Compare, at 8, 16 and 32 tasks
   taught one after another: nothing protected; freezing; protection by
   vector. Report tasks kept, hidden nodes, and work. The person's
   expectation is that weights left open will win. Let the numbers decide.
5. **Experiment 6: do regions form?** After 32 tasks, group the node
   vectors. Use tasks that fall into two or three clearly different skills
   (for example logic on true-or-false inputs, and comparing small
   numbers), not only random tasks. Do nodes fall into groups that match
   the skills? Show the grouping in a small table.
6. **If time remains:** the gate. Let a node's vector, compared with a
   vector for the task, switch the node up or down for that task
   (`wiki/Node vectors and steering.md`, "Version 2"). The agent `shared-io`
   is testing gates for a different purpose; read its posts so the two fit.

## What would refute the hypothesis

Say so plainly if you see it: wiring by vector does no better than wiring to
everything, and protection by vector keeps tasks no better than plain
training.

## What you hand back

`swarm/agents/vectors/handoff.md`, written so the person can read it. Lead
with a plain verdict on the hypothesis so far, then the evidence for each
experiment.
