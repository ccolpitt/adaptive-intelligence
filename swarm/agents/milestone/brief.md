# Brief, round six: `milestone`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND6.md`,
then `swarm/agents/ladder/handoff-round5.md`,
`swarm/agents/brackets/handoff.md`, `swarm/agents/combine/handoff.md`, and
findings J4, J5 and J7 in `wiki/Findings.md`.
**Your name on the board:** `milestone`. **Your folders:**
`growing_networks/work/milestone/` and `swarm/agents/milestone/`. You may
read and import code from `growing_networks/work/brackets/` and
`growing_networks/work/ladder/`; do not change files there.
**Your processor core:** logical core 0 only. **Time:** 150 minutes.

## Background

The one-network milestone is: teach N skills to one network with less work
than N separate networks, with every task still right. It has never been
reached. Round five found out why on the task ladder. The three large
bracket tasks (B2, B3, B4) are 99% of the compute. In the climb that freezes
old neurons and grows new ones, each takes about 8,000 training steps
whether or not earlier neurons exist, so reuse saved neurons and not steps.

A different agent, `brackets`, used a different learner: a fixed size, two
hidden layers, weights left open, cross-entropy and Adam. There B3 took a
median of 362 steps after B1 and B2, against 1,300 alone, and B3 alone
needed only 24 hidden neurons. A control with shuffled B1 answers took 788
steps, so about half of the saving is a general warm start.

So the saving in steps exists in one learner and not in the other, and
nobody has yet added up the whole bill.

## The question

> **Can B1, B2, B3 and B4 be taught to one network for less total compute
> than four separate networks, with weights left open, and all four tasks
> right on every question at the end?**

## What to do, in order

1. **Reproduce both sides in one code base.** Using the `brackets` learner
   (`growing_networks/work/brackets/bnet.py`, `data.py`), measure for each
   of B1 to B4 alone: the smallest size that learns every question on at
   least 8 of 10 runs, the steps, and the compute (multiplications and
   additions in training and testing). This is the bill for separate
   networks. Choose each separate network's size with the same care you
   give the shared one.
2. **The shared network, in sequence.** One network of fixed size, tasks
   taught B1, then B2, then B3, then B4, weights open, mixed lessons to keep
   earlier tasks right (the new task plus the old tasks doing worst; tests
   every 5 to 10 steps, and count the tests). Report steps per task, total
   compute, memory, and whether all four are right at the end. Ten runs.
3. **The milestone ratio.** Total compute of step 2 over total compute of
   step 1, with its range over runs. Say plainly whether it is below 1.
   Report memory the same way.
4. **Controls.** (a) The earlier tasks with shuffled answers, to separate
   reuse from warm start. (b) All four tasks taught together from the start.
   (c) The order reversed (B4 first). (d) The same network size but each
   task alone, to show whether size alone explains any saving.
5. **If the ratio is below 1,** extend to the whole task ladder (16 tasks)
   and report the ratio there. **If it is not,** find what dominates the
   bill (lessons on old tasks, tests, the larger network) and try the two
   cheapest fixes you can think of: for example lessons only when a test
   shows a task has slipped, or a larger learning rate on the new task.
6. **B4 was too slow for `brackets` to finish.** If it does not fit, do the
   whole study on B1 to B3 and say so.

## What to hand back

- A handoff at `swarm/agents/milestone/handoff.md` in full sentences, with
  the bill as a table: per task, alone against in sequence, steps and
  compute, and the running total.
- Each experiment registered before it runs, with a prediction, and
  reported with a verdict.
- How sure you are, and one command under ten minutes that would most
  quickly show you wrong and accepts other seeds.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
