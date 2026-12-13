# 20261214 Brief, round eleven: `kinds`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND11.md`,
then findings K5, L2, N3, M5 and M2 in `wiki/Findings.md`,
`swarm/agents/parts/handoff.md`, `swarm/agents/products/handoff.md`,
`swarm/agents/pointer/handoff.md`, and section 0 of
`wiki/Formal definitions.md`.
**Your name on the board:** `kinds`. **Your folders:**
`growing_networks/work/kinds/` and `swarm/agents/kinds/`. You may import
code from `growing_networks/work/parts/`, `products/`, `pointer/` and
`squeeze/`; do not change or write files there.
**Your processor core:** logical core 2 only. **Time:** 150 minutes.

## Background

An ordinary neuron adds up its inputs, each scaled by a weight. We have
found that some tasks are learned by much smaller networks when other
kinds of neuron are allowed. A product neuron multiplies two sums of its
inputs; with it the calculator task needs 4 hidden neurons instead of 8.
A softmax group is a group of neurons whose outputs are made to add up to
one, so they act as shares; with it a task of picking the item being
pointed at is answered on pairings never seen in training, where every
other network scored zero. A growth rule that tries each kind when
learning stalls picked the right kind on two tasks and was fooled by a
shortcut on a third (finding N3).

The project owner's direction, in the owner's words:

- "Let's be open to expanding the diversity of neuron types!"
- "But we should punish having too many. I want a simple encoding of
  operations. DNA has 4 types."
- "If we can make dense, extremely general-purpose bundles of these
  neurons that work together, we could be on to something."

And the rule of no outside hands: a kind of neuron must be something an
ordinary PyTorch program computes from the neuron's inputs. Nothing
outside the network may set it.

## The question

> **What is the smallest set of kinds of neuron that lets a growth rule
> build small networks for all of our tasks, and are there small bundles
> of neurons, used as one unit, that help on many different tasks?**

## What to do, in order

1. **Define the candidates exactly.** For each kind: what it computes
   from its inputs, its gradient (check against a finite difference), and
   what it costs in compute and in stored numbers. Kinds in use: the
   ordinary adding neuron; the product neuron; the hard gate, as a
   connection from one neuron that multiplies another neuron's output by
   exactly 0 or 1; the softmax group. New candidates: a neuron that
   passes on the largest of its inputs; a neuron that says whether two of
   its inputs are equal or which is larger; a neuron that divides one sum
   by another, or raises inputs to a learned power; a neuron that keeps a
   running total across the positions of a sentence.
2. **A set of tasks to judge on**, each with a third of its questions
   held back for testing only: sums and differences; comparisons; the
   calculator task; bracket tasks 1 and 2; the pointer task; "which is
   the largest of four numbers"; a shape-and-colour task with pairs held
   back, made from numbers as in `parts`; counting how many of eight
   inputs are on.
3. **Each kind alone, and all together.** For every task and every kind
   (with ordinary neurons always allowed): the smallest network that
   learns every training question on at least 8 of 10 runs, its compute,
   and the share of held-back questions answered. This shows what each
   kind is for.
4. **A cost for every kind used.** Give the growth rule the whole menu
   and charge it for each distinct kind a network contains, in addition
   to the usual cost of work. Judge trial parts partly on a slice of
   training questions set aside (finding N3 found that judging only on
   speed of learning picks shortcuts). Which kinds survive? Then find the
   smallest set of kinds with which every task is still learned in a
   network no more than a quarter larger than its best, and say what is
   lost with each kind left out. If four kinds are enough, say which
   four.
5. **Bundles.** Look at the networks the rule built. Which small groups
   of connected neurons turn up again and again across tasks (for
   example a product neuron feeding a hard gate, or a scoring neuron
   feeding a softmax group)? Take the three most common as bundles: units
   the rule may add in one step. Does offering bundles make networks
   smaller or learning cheaper? Score each bundle by the number of
   different tasks on which the rule chose it. Charge a bundle's
   description once, however many times it is used.
6. **Write the survivors down** as definitions in the style of
   `wiki/Formal definitions.md`, and post them on the board as a
   proposal.

## What to hand back

- `swarm/agents/kinds/handoff.md`, dated in its title, written for a
  reader who was not there. Sections: the plain answer; each kind in one
  plain sentence and one formula; a table of task against kind (smallest
  network and share of unseen questions answered); the smallest set; the
  bundles; the rule of no outside hands; how sure you are; the command
  that would show you wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
