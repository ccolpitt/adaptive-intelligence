# Brief, round seven: `ladder16`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND7.md`,
then findings K1, K3 and K5 in `wiki/Findings.md`,
`swarm/agents/milestone/handoff.md`, `swarm/agents/chooser/handoff.md`, and
the script `growing_networks/work/coordinator/ladder_ratio.py`.
**Your name on the board:** `ladder16`. **Your folders:**
`growing_networks/work/ladder16/` and `swarm/agents/ladder16/`. You may
import code from `growing_networks/work/milestone/`, `chooser/`,
`brackets/` and `pointer/`; do not change files there.
**Your processor core:** logical core 0 only. **Time:** 150 minutes.

## Background

The one-network milestone is: teach N skills to one network with less work
than N separate networks, every task still right. In round six it was
reached on the four bracket tasks (about 0.8 times). On the whole task
ladder of 16 tasks the coordinator measured 1.03 times: about even.

That whole-ladder figure used the `chooser` learner: one hidden layer, a
random choice among tasks not yet learned, no lessons on old tasks. The
four-task result used the `milestone` learner: two hidden layers, tasks in
easy-to-hard order, lessons on old tasks. Nobody has combined them. Three
large bracket tasks are 99% of the bill on both sides, so that is where
the result is decided.

## The question

> **Can all 16 tasks of the task ladder be taught to one network for
> clearly less total compute than 16 separate networks, with every task
> right on every question at the end?**

"Clearly" means a median ratio below 0.9 and below 1 on at least 8 of 10
runs, with both sides tuned as `swarm/ROUND7.md` requires.

## What to do, in order

1. **The separate bill, done properly.** For each of the 16 tasks alone:
   sizes up to at least 96 hidden neurons, learning rates 0.01, 0.03 and
   0.1, one and two hidden layers. Take the cheapest setting that learns
   every question on every tuning run. This is the number to beat; make it
   as low as you honestly can.
2. **The shared network.** Start from the best of round six and combine:
   two hidden layers, weights left open, easy-to-hard order, no training of
   tasks already learned, lessons only on tasks that a test shows have
   slipped. Tune its size and learning rate the same way. Report the ratio
   on ten seeds not used for tuning.
3. **Which part matters.** Remove one ingredient at a time and report the
   ratio: one hidden layer; lessons at every step; a random order; a
   smaller network.
4. **Product neurons.** Replace some or all hidden neurons with product
   neurons (`growing_networks/work/pointer/pnet.py`) on both sides. They
   halved the calculator and B1. Does the ratio move?
5. **Where the bill goes.** A table per task: alone against in sequence,
   steps and compute, and the running total, as `milestone` gave for four
   tasks. Say after which task the one network pulls ahead, if it does.
6. **If the ratio is clearly below 1,** check memory too, and say what the
   peak memory during training is on each side.

## What to hand back

- `swarm/agents/ladder16/handoff.md` in full sentences, with the bill.
- Each experiment registered before it runs and reported with a verdict.
- How sure you are, and one command under ten minutes that accepts other
  seeds and would most quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
