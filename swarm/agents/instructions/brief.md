# Brief, round five: `instructions`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md`, `swarm/ROUND4.md`,
`swarm/ROUND5.md`, then `wiki/Node vectors and steering.md`,
`wiki/Channels and shared outputs.md`, and the handoffs
`swarm/agents/shared-io/handoff.md` and `swarm/agents/vectors/handoff.md`.
**Your name on the board:** `instructions`. **Your folders:**
`growing_networks/work/instructions/` and `swarm/agents/instructions/`.
**Your processor core:** logical core 11 only. **Time:** 150 minutes.

## Background

A **skill** is a family of related tasks. **Mastery** of a skill is how well
the network does on tasks of the family that it was never trained on. Until
round four we had never measured it.

Round four measured it once. Each logic task was described by an
instruction built from parts: which basic function, and which inputs are
flipped. Trained on 26 of the 32 combinations, the network answered the 6 it
had never seen at 83% to 86%, with no further training (`s009`, `s010`). A
free learned label per task carried nothing (52%, chance).

The person has a hypothesis that fits this: **every neuron should carry a
vector that says what it is for.** In its simplest form (a record of which
tasks lean on the neuron) it did not help. But there is a second form,
described in `wiki/Node vectors and steering.md` as "Version 2: a key". Each
neuron has a vector. Each task has a vector. The match between the two sets
a signed gate on the neuron. Round four's `shared-io` ran this as one arm
and it worked for shared outputs. What nobody has tested is the reason the
idea matters: if the task's vector is computed from its instruction, tasks
with similar instructions switch on similar neurons, and a new task should
work without training.

This is also how meaning arises in a language model: things that must
behave alike are pushed to have similar vectors.

## The question

> **How far can mastery of a skill be pushed, and can the network learn the
> structure of an instruction instead of being handed it?**

## What to do, in order

1. **Reproduce the round-four result in your own code** (26 trained
   combinations, 6 held back, signed gate from a structured instruction),
   as your baseline and as an independent check of `s009`. Say whether your
   number agrees.
2. **Neuron vectors as keys.** Compute each task's vector from its
   structured instruction through a small learned map. Give every hidden
   neuron its own learned vector. The gate on a neuron is the match between
   the two, squashed to between -1 and +1. Compare with the direct gate of
   step 1 on held-back tasks: accuracy, how many tasks are answered fully
   right, compute and memory. Do neurons with similar vectors do similar
   jobs? Show it in a small table.
3. **A bigger skill.** Go beyond 32 logic combinations. For example:
   three-input functions built from a base function, flips of inputs, and a
   flip of the answer; or number tasks built from a relation (equal, less
   than, one more) and an offset. Hold back whole combinations and report
   mastery as the number trained grows.
4. **Learning the structure.** Give each task only a free learned vector,
   as in the test that failed, but add what a language model has: pressure
   for tasks that behave alike to have similar vectors. Ideas to try: a
   small vector size so tasks must share; training many tasks at once;
   building each task's vector as a sum of a few learned part-vectors chosen
   by the network. Then find a held-back task's vector from a few of its
   questions with the network fixed. Does it now beat teaching a fresh
   network those questions? Round two and round four both failed here; say
   plainly if it fails again.
5. **Two skills.** Logic and number comparison on the same network and the
   same yes-or-no output. Do the task vectors of the two skills fall into
   two groups? Do the neurons?
6. **If time remains:** a new part. Add a base function the network has
   never seen. How many of its tasks must be taught before the rest work?

## What you hand back

`swarm/agents/instructions/handoff.md`. Lead with mastery on held-back
tasks for each way of describing a task, in one table, and a plain verdict
on neuron vectors used as keys. Name the command the coordinator should
re-run to check you.
