# Brief, round seven: `products`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND7.md`,
then findings J5 and K5 in `wiki/Findings.md`,
`swarm/agents/pointer/handoff.md`, `swarm/agents/pointer/notes.md`, and
section 2 of `wiki/From skills to language.md`.
**Your name on the board:** `products`. **Your folders:**
`growing_networks/work/products/` and `swarm/agents/products/`. You may
import code from `growing_networks/work/pointer/` and `brackets/`; do not
change files there.
**Your processor core:** logical core 3 only. **Time:** 150 minutes.

## Background

A product neuron outputs the product of two weighted sums of its inputs.
In round six it halved the network on the pointer task (4 hidden neurons
against 8 for 8 items), the calculator (4 against 8) and B1 (3 against 6),
and a network given both kinds kept only product neurons. Three things
were left open.

- It did not learn B2 (three terms) at any size up to 48. The agent's guess:
  one layer of products can combine only two things.
- A growth rule that tries both kinds when learning stalls chose a product
  neuron only a third of the time, and ended worse than always choosing
  products.
- A softmax group (an activation function over a group of neurons whose
  outputs add up to one) answered held-back pairings of pointer and item at
  1.00, where everything else scored 0.00. But it was built by hand, with
  one small circuit reused at every position.

The project owner wants attention to arise mostly by itself, and asked
whether this road can support it.

## The question

> **Do product neurons in two layers learn the bracket tasks B2 to B4 in a
> smaller, cheaper network than adding only, and can a growth rule be made
> to choose the right kind of neuron by itself?**

## What to do, in order

1. **Two layers of products.** Second-layer product neurons read the
   inputs and the first layer. Smallest network that learns every question
   on at least 8 of 10 runs, and training compute, for B2, B3 and B4 (B4 if
   it fits your time), against adding only with two layers. Try mixed
   layers too. If it still fails, find out why with a smaller case: a
   three-term task on tiny numbers.
2. **Why did the growth rule choose badly?** Look at how it scores a
   candidate neuron. Try at least two better tests: train each candidate
   for a few steps before judging; judge by the fall in loss per unit of
   added work. Report how often each picks a product neuron and the final
   size and work, on the pointer task, the calculator and B1, ten runs.
3. **Held-back combinations.** For the calculator and B1 with product
   neurons, hold back some operator-and-number pairings. The pointer task
   scored 0.00 without a softmax group. Do products do better here? Report
   beside the two baselines in `swarm/ROUND6.md`.
4. **Can the softmax circuit be found, not built?** Give a growth rule
   three kinds of part (adding neuron, product neuron, a softmax over a
   group it may choose) and the pointer task with held-back pairings in
   the score. Does it assemble something that generalises? Then the same
   without reusing one circuit at every position: how much of the
   generalisation came from the reuse?
5. **Write the definitions.** A product neuron and a softmax group, in the
   terms of `wiki/Formal definitions.md` (what is stored, what is
   computed, the gradient, what each costs in compute and memory), and the
   smallest form of "reuse one circuit at several places" that the formal
   language would need. Post it on the board as a proposal.

## What to hand back

- `swarm/agents/products/handoff.md` in full sentences, with tables.
- Each experiment registered before it runs and reported with a verdict.
- How sure you are, and one command under ten minutes that accepts other
  seeds and would most quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
