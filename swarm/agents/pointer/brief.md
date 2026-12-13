# Brief, round six: `pointer`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND6.md`,
then section 2 of `wiki/From skills to language.md`, finding J5 in
`wiki/Findings.md`, `swarm/agents/brackets/handoff.md`, and section 9 of
`wiki/Formal definitions.md`.
**Your name on the board:** `pointer`. **Your folders:**
`growing_networks/work/pointer/` and `swarm/agents/pointer/`. You may import
code from `growing_networks/work/brackets/`; do not change files there.
**Your processor core:** logical core 4 only. **Time:** 150 minutes.

## Background

The project owner asked whether the road this project is on, with formal
building blocks, rules and tasks, will support attention in the future, and
wants attention to arise mostly by itself and not be built in.

An attention head does three things. For each pair of items it multiplies
two activities to get a score. It turns the scores for one item into shares
that add up to one. It passes each item's content along in proportion to
its share.

The project has one multiplying building block, the gate: a connection that
multiplies a neuron's whole output by a number from -1 to +1. In round five
the agent `brackets` tested it on the calculator and bracket tasks. It did
not pay for itself: the smallest network was the same size or larger with
the gate, and when any input was allowed to gate any neuron the network did
not choose the operators. Its conclusion: a gate on a whole neuron is not
the multiplying circuit these tasks want. The untried forms are a true
product of two signals, and a task that is about selection.

## The question

> **Is there a multiplying building block, and a task, for which a network
> scored on work chooses multiplication over addition, and ends smaller and
> cheaper because of it?**

## What to do, in order

1. **The pointer task.** The input is k items (each a small number or a few
   true-or-false values) and a pointer naming one of them. The answer is
   the item named. Build it for k = 2, 4 and 8. This is the smallest task
   that is purely selection.
2. **Three kinds of network on it.** (a) Adding only. (b) The existing gate
   on a neuron's output, with the pointer inputs allowed to gate. (c) A
   true product: a neuron whose output is the product of two weighted sums,
   or equivalently a connection whose weight is set by another neuron.
   Write its forward pass and gradient exactly, and check the gradient
   against a finite difference. For each, find the smallest network that
   answers every question on at least 8 of 10 runs, and its compute per
   question. How do the three grow with k?
3. **Does the network choose it?** Give a network both adding and
   multiplying parts, with a cost on connections, and see which it keeps.
   Then let a growth rule add either kind of part on a stall, scored on
   work, and report which kind it adds.
4. **Shares that add up to one.** Add an activation function over a group
   of neurons (softmax) and test whether the pointer task then needs a
   network whose size does not grow with k. Say precisely what the new
   building block is.
5. **Back to the calculator.** With the true product, repeat the
   `brackets` comparison on the calculator task and B1. Does the product
   pay where the gate did not?
6. **Held-back combinations.** For the pointer task, hold back some
   pairings of pointer and item values. A circuit that has learned
   selection should answer them; one that has memorised should not.
   Report beside the two baselines in `swarm/ROUND6.md`.
7. **Write down what an attention head would need** in the terms of
   `wiki/Formal definitions.md`: which building blocks exist, which are
   missing, and the smallest additions. Post it on the board as a proposal.

## What to hand back

- A handoff at `swarm/agents/pointer/handoff.md` in full sentences, with a
  table of network kind against smallest size and compute for each k.
- Each experiment registered before it runs, with a prediction, and
  reported with a verdict.
- How sure you are, and one command under ten minutes that would most
  quickly show you wrong and accepts other seeds.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
