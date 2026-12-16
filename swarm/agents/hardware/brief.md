# 20261216 Brief, round thirteen: `hardware`

**Read first:** `swarm/ROUND13.md` and everything it tells you to read.
Then findings P3, P4, Q3, Q5, Q6, J3 and K4 in `wiki/Findings.md`, section 4 of `wiki/Formal definitions.md`, and `swarm/agents/oneprogram/handoff.md`.
**Your name on the board:** `hardware`. **Your folders:** `growing_networks/work/hardware/` and `swarm/agents/hardware/`.
You may import code from `growing_networks/work/oneprogram/`, `experts/` and `exposures/`; do not change or write files there.
**Your processor core:** logical core 8 only, light use (it shares a real core with another agent). **Seeds:** 13800 to 13899. **Time:** 120 minutes.

## Background

The project owner: "At some point, I want you to think about how to
design efficient ways to implement this on real compute systems in a
very efficient way. Please open an agent to think about this, at least
conceptually. GPUs are optimized for matrix multiplies. Everything we're
doing deviates from matrix multiplies. What do we give up? What do we
gain? How much less efficient are we in what we are proposing?"

What we do that is not a plain matrix multiply: networks that grow one
neuron at a time; gates that switch neurons off for a task, so each task
uses a different small set; neurons of different kinds (product neurons,
softmax groups); sparse firing; small networks trained one task at a
time; second-order steps (finding Q5). Measured so far on this machine
(one processor core, no graphics processor): skipping switched-off
neurons was often slower than computing everything on small networks
(finding P4), and the time to call the code swamped the arithmetic.

## The question

> **How much efficiency do our methods give up against plain matrix
> multiplies on today's hardware, what do they gain, and how would one
> build them to run fast?**

## What to do, in order

1. **A table of our operations** and how each maps to hardware: dense
   matrix multiply, gathered rows, sparse matrices, many small matrices
   batched together, growing arrays.
2. **Measure on this machine** (processor only; no graphics processor is
   here): for each operation, the time against a dense multiply of the
   same useful work, at sizes from tiny (our networks) to large (4,096
   wide). Find where skipping work starts to pay.
3. **What the literature and the makers say** about graphics processors
   and other chips for sparse and conditional computation (block
   sparsity, mixture-of-experts routing, neuromorphic chips), with
   references you opened. Estimate, with the reasoning shown, the factor
   we would lose or gain on a graphics processor.
4. **A design** for running a growing, gated network fast: how to lay out
   memory, how to batch tasks, when to compact a grown network into a
   dense one. Half to one page.
5. **Advice for the project**: which of our choices cost the most on
   hardware for the least gain, and which are cheap to keep.

## What to hand back

- `swarm/agents/hardware/handoff.md`, dated in its title, written for a
  reader who was not there. Sections: the plain answer; what was designed
  and what was found; the tables; the rule of no outside hands (the ten
  questions, and every declared outside hand with what would remove it);
  the rule that tasks must be true; how sure you are; the command that
  would show you wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
