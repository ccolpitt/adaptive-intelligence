# Brief, round nine: `parts`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND9.md`,
then findings K5, L2, M2 and M5 in `wiki/Findings.md`,
`swarm/agents/products/handoff.md`, `swarm/agents/squeeze/handoff.md` and
`swarm/agents/pointer/handoff.md`.
**Your name on the board:** `parts`. **Your folders:**
`growing_networks/work/parts/` and `swarm/agents/parts/`. You may import
code from `growing_networks/work/products/`, `pointer/`, `squeeze/` and
`brackets/`; do not change or write files there.
**Your processor core:** logical core 2 only. **Time:** 150 minutes.

## Background

Different tasks have turned out to want different building blocks.

| Task | What worked |
|---|---|
| Sums, comparisons | A few adding neurons, grown from one with weight decay |
| Calculator, bracket tasks | Product neurons (a product of two weighted sums), in two layers for the larger ones |
| Pointer task; "what colour is the triangle?" | A softmax group (outputs of a group of neurons that add up to one) |
| Shape and colour never shown together | A hard gate that closes inputs |

Each of these was found by a person trying parts one task at a time. Two
results suggest a rule could do it. A growth rule that scores a trial part
by the fall in loss per unit of work chose product neurons by itself. And
a rule chose the softmax group on 10 of 10 runs, but only when its score
included questions held back from training. Growing from one neuron with
weight decay and stopping at the first fit answered ten times more unseen
questions on sums.

## The question

> **Can one growth rule, offered a menu of parts and scored on work and on
> questions held back from training, build for each kind of task a network
> that is small and answers unseen questions, without being told which
> part the task wants?**

## What to do, in order

1. **One rule.** Start from one neuron. When learning stalls, try each
   kind of part on the menu (adding neuron, product neuron, softmax group,
   hard gate on inputs) for a short while and keep the best. Weight decay
   on. Stop at the first network that gets every training question right.
   Two ways of scoring a trial: fall in training loss per unit of work;
   the same plus accuracy on a slice of the training questions set aside
   for checking (never the held-back test questions). Count the trials in
   the bill.
2. **Five kinds of task**, each with a third of its questions held back
   for testing only: sums and differences; comparisons; the calculator
   with operator-and-number pairings held back; the pointer task with
   pairings held back; and a small shape-and-colour task with pairs held
   back (make it from numbers, not pictures: a few inputs for shape, a
   few for colour, with the shortcut that each colour appears with only
   some shapes).
3. **For each task and each way of scoring**, ten runs: which parts were
   chosen; hidden neurons and connections at the end; training compute;
   accuracy on the held-back test questions, beside the two baselines of
   `swarm/ROUND6.md` and beside the best single-part network a person
   would have picked.
4. **How big must the checking slice be?** A quarter, a tenth, a
   twentieth of the training questions.
5. **Two layers.** Let the rule place a new part after existing ones.
   Does it find two layers of products for a three-term bracket task?
6. **Write the rule down** in the terms of `wiki/Formal definitions.md`:
   what it observes, what rule state it keeps, what it changes. Post it on
   the board as a proposal.

## What to hand back

- `swarm/agents/parts/handoff.md` in full sentences, with a table of task
  against parts chosen, size and held-back accuracy.
- Each experiment registered before it runs and reported with a verdict.
- How sure you are, and one command under ten minutes that accepts other
  seeds and would most quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
