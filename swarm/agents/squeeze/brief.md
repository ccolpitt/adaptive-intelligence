# Brief, round eight: `squeeze`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND8.md`,
then findings L1, L2, L3 and K5 in `wiki/Findings.md`,
`swarm/agents/language/round7/handoff.md` and
`swarm/agents/products/handoff.md`.
**Your name on the board:** `squeeze`. **Your folders:**
`growing_networks/work/squeeze/` and `swarm/agents/squeeze/`. You may import
code from `growing_networks/work/arith_language/`, `pointer/`, `products/`
and `brackets/`; do not change files there.
**Your processor core:** logical core 3 only. **Time:** 150 minutes.

## Background

This project ranks networks by accuracy first and then by work: the
multiplications and additions done, and the numbers stored. Minimising
work was adopted for efficiency. Round seven gave a hint that it may do
more. On a small language of arithmetic, a network with 20 hidden neurons
learned every training sentence and answered 0.04 of held-back sums, which
is chance. Squeezed to 4 hidden neurons with weight decay, it answered
0.42. The simple rule "a + b equals b + a" answers 0.64.

If the smallest network that fits the training questions is also the one
that answers unseen questions best, then minimising work is how this
project gets rules instead of memory, and the growth rules should be built
around it. That has not been tested on purpose.

## The question

> **Across several kinds of task, is the network that does the least work
> while still fitting its training questions also the one that answers
> held-back questions best? And which way of squeezing works best?**

## What to do, in order

1. **Tasks with questions to hold back.** At least four kinds: sums and
   differences on small numbers; the calculator task with operator-and-
   number pairings held back; the pointer task with pairings held back;
   comparisons (less, equal). Hold back a third. For each, name a simple
   rule a person might use and what it would score.
2. **Size against held-back accuracy.** For each task, networks from the
   smallest that fits to several times larger. Report held-back accuracy
   for every size, ten runs each. Is the smallest best? Is there a size
   beyond which it falls to chance?
3. **Ways of squeezing.** Compare: fewer neurons; weight decay; a cost on
   activity; removing connections after training while the training
   questions stay right; growing from nothing and stopping at the first
   size that fits. Which gives the best held-back accuracy for the least
   work?
4. **Kinds of neuron.** Repeat step 2 for adding neurons, product neurons
   and a softmax group. Round seven found products do not help held-back
   calculator pairings but a softmax group answers held-back pointer
   pairings fully. Does squeezing change that?
5. **Training longer.** Published work reports that a network which has
   memorised sometimes finds the rule much later if trained on with weight
   decay (from memory, not checked). Test it on sums: does held-back
   accuracy rise long after the training questions are all right, and at
   what cost?
6. **A rule for the growth rules.** State, from your results, what a
   growth rule should do to end with a network that answers unseen
   questions: when to stop growing, and when to shrink.

## What to hand back

- `swarm/agents/squeeze/handoff.md` in full sentences, with a table of
  task against size and held-back accuracy.
- Each experiment registered before it runs and reported with a verdict.
- How sure you are, and one command under ten minutes that accepts other
  seeds and would most quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
