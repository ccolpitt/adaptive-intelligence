# Brief, round five: `combine`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md`, `swarm/ROUND4.md`,
`swarm/ROUND5.md`, then `wiki/Findings.md` (sections A and D), and the
handoffs `swarm/agents/shared-io/handoff.md`,
`swarm/agents/open-weights/handoff.md` and `swarm/agents/vectors/handoff.md`.
**Your name on the board:** `combine`. **Your folders:**
`growing_networks/work/combine/` and `swarm/agents/combine/`.
**Your processor core:** logical core 3 only. **Time:** 150 minutes.

## Background

In round four, three agents each found one piece of the answer, each in its
own code.

- `shared-io` showed that one answer neuron can serve many tasks when the
  task multiplies each hidden neuron by a number from -1 to +1 (a signed
  gate). But it also found that this does not stop old tasks being
  forgotten: taught one after another with nothing frozen, 3.1 of 8 tasks
  were kept.
- `open-weights` showed that at a fixed size, leaving weights open and
  mixing the two weakest old tasks into every step keeps all 32 tasks,
  where freezing runs out of room. But it used a separate answer neuron for
  every task.
- `vectors` showed that with nothing protected, the network needs a third
  of the neurons and still gets 87% to 90% of all questions right.

Nobody has put the first two together. The person's aim needs both: a
fixed set of outputs, limited neurons, and tasks arriving one after
another without end.

## The question

> **With one shared answer neuron, a signed gate, open weights and mixed
> lessons, at a fixed size, does one network keep every task taught one
> after another? What does it cost against separate networks?**

## What to do, in order

1. **Build the combined learner** in your own folder. Start from
   `growing_networks/work/shared_io/sio.py` or
   `growing_networks/work/open_weights/ow.py`, whichever is easier; copy,
   do not edit theirs. One input channel for the question, one instruction
   channel for the task, one answer neuron. Cross-entropy loss. Work counted
   as compute and memory.
2. **The main experiment.** Tasks: truth tables on five true-or-false
   inputs, both random and related, taught one after another, 8, 16 and 32
   of them. Size fixed at what teaching all tasks together needs. Arms:
   - shared answer neuron, signed gate, open weights, mixed lessons (the
     combined learner);
   - the same with a separate answer neuron per task (round four's
     open-weights result, as the control);
   - shared answer neuron, signed gate, with the gate values of old tasks
     frozen and the weights open;
   - shared answer neuron, signed gate, everything an old task uses frozen;
   - all tasks taught together (the mark to beat).
   Report tasks kept at the end, compute, memory, and the share of hidden
   neurons that fire for each task. Ten runs.
3. **Does each task touch only a few neurons?** Push gates toward zero with
   a small penalty and report how few neurons a task can use before tasks
   are lost. Under the work measure, a neuron that is switched off costs
   nothing, so this is where compute should fall. Then test the natural
   protection idea again: a neuron switched off for a task gets no
   correction from it. With sparse gates, are old tasks kept without mixed
   lessons?
4. **Against separate networks.** For the best arm, compute and memory
   against the same tasks learned by separate small networks. This is the
   break-even question: does one shared network now cost less?
5. **When the network is full.** Let it grow only when a new task cannot be
   learned after mixed lessons have been tried, and say how often that
   happens up to 64 tasks.
6. **If time remains:** re-teach all tasks together once the network is
   full, then remove neurons nothing needs (`ow004` found this is the only
   thing that shrinks the network).

## What you hand back

`swarm/agents/combine/handoff.md`. Lead with a plain answer to the question
in the box, one table of the arms, and the command the coordinator should
re-run to check you.
