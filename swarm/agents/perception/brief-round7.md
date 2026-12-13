# Brief, round seven: `perception`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND7.md`
(in the main folder), then finding K6 in `wiki/Findings.md`,
`swarm/agents/perception/handoff-round6.md`, and
`wiki/Channels and shared outputs.md`.
**Your name on the board:** `perception`. **Your folders:** the working
copy `.worktrees/perception` (branch `swarm/perception`; commit there,
never push, never commit weight files) and `swarm/agents/perception/`.
Earlier agents with your name worked here; build on their files, do not
overwrite results.
**Your processor cores:** logical cores 11 and 12 only. **Time:** 150
minutes.

## Background

The project owner wants seeing built from the bottom toward recognising
objects: "Recognize colors. Recognize shapes. Recognize shapes and colors
at the same time. Recognize shapes that fit together." And wants meanings
that are experienced as well as named.

Round six found:

- A reader that counts lines, placed in front of a part that knows "less"
  on numbers, answered "which picture has more lines" 93.5% right with no
  labelled pairs.
- Counting needs many pictures: 92% exact from 3,000.
- A count never shown in training was never given (2.6% exact), though
  99.8% of answers were within one. The answer had one output per count,
  so an unseen count had no output that had ever been trained.
- One network naming a number from a number, lines, dots or a digit shared
  part of the meaning across the four (49% against a chance of 14%).
- Easier seeing tasks first did not make counting cheaper. This is the
  third round with that result. Part of the test was flawed, because later
  rungs overwrote earlier ones.

## The question

> **With an answer code that carries order, can a count never shown in
> training be given? And when shape and colour are learned separately, can
> a shape-and-colour pair never shown together be named?**

## What to do, in order

1. **An answer code with order.** Replace the one-output-per-count answer
   with a code where neighbouring counts are neighbours: for example a
   single number, or a row of outputs that switch on one after another.
   Train with counts 6, or 6 and 7, or 4, held back. Report exact and
   within-one accuracy on the held-back counts beside the two baselines in
   `swarm/ROUND6.md`. Four runs.
2. **Shape and colour compose.** Small pictures of one object with a shape
   (say 4 kinds) and a colour (say 4, as colour planes or grey levels).
   Two outputs, one for shape and one for colour, on a shared body. Hold
   back some pairs (for example the red triangle is never shown). Report
   accuracy on held-back pairs for: the two-output network; one output per
   pair; and the two-output network taught shape first, then colour, with
   mixed lessons. This is the smallest test of recognising an object as a
   combination of things already known.
3. **Two objects.** Pictures with two objects. "What colour is the
   triangle?" needs the network to bind a colour to a shape. Report what
   it takes, and whether a product neuron
   (`growing_networks/work/pointer/pnet.py`) or a softmax group helps, as
   it did for the pointer task.
4. **Fewer pictures for counting.** Counting from 300 pictures is at 63%.
   Try the two cheapest things that should help: the same picture shifted
   and flipped; and a body that first learned "is there a line here" on
   small patches, with weights left open and the shuffled-answer control.
5. **The shared meaning, again.** Repeat the four-channel test with the
   ordered answer code from step 1 and four runs. Does the share of meaning
   that is common across channels go up?

## What to hand back

- `swarm/agents/perception/handoff-round7.md` in full sentences, with the
  tables.
- Each experiment registered before it runs and reported with a verdict.
- A commit of your code in the working copy.
- How sure you are, and one command under ten minutes that accepts other
  seeds and would most quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
