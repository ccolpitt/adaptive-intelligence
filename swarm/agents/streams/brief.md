# Brief, round six: `streams`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND6.md`,
then sections 1 and 2 of `wiki/From skills to language.md`,
`wiki/Tasks and skills.md`, `wiki/Representations.md`, and
`swarm/agents/instructions/handoff.md`.
**Your name on the board:** `streams`. **Your folders:**
`growing_networks/work/streams/` and `swarm/agents/streams/`.
**Your processor core:** logical core 2 only. **Time:** 150 minutes.

## Background

The project owner wants the system to grow toward language: "next token
prediction should be one of many tasks". The owner also asked how a vector
attached to a token in a language model relates to what the neurons of this
project mean.

The coordinator's working hypothesis is on the wiki page named above. In
short: every exact task is already a next-symbol problem. Write "add" as the
symbols `2 + 3 =` and predicting the next symbol, `5`, is the task. A symbol
is an input neuron, and its vector (its embedding) is the list of weights on
the connections leaving that input neuron. So no new building block is
needed to begin.

Nothing of this has been tested. This is the first experiment on it.

## The question

> **When a task the network already knows from numbers is shown instead as
> symbols, does it reuse the neurons it built, and do the symbols' vectors
> come to carry the meaning of the numbers?**

## What to do, in order

Keep everything small: numbers 0 to 7 or so, tasks from the task ladder
(one more, less, equal, add), cross-entropy, Adam.

1. **Symbols at fixed positions first, with no memory needed.** Each
   position has one input neuron per symbol (digits and operators). The
   answer is a choice among symbols. This needs no delayed connections.
   Teach "add" this way and report size, steps and compute.
2. **Do the symbols' vectors take on meaning?** Give each symbol a short
   learned vector shared across positions (an embedding), and after
   training look at the digit vectors. Are neighbours in value neighbours
   in the vector space? Report the correlation between distance in value
   and distance between vectors, against a control with shuffled symbols,
   and for a task where order should not matter (equal) against one where
   it should (less, add).
3. **Reuse across the two ways of showing a number.** Teach the task from
   numbers first (the code used on the task ladder), then from symbols, on
   one network. Does the symbol version take fewer steps and fewer new
   neurons than from nothing? Include the shuffled-answer control for a
   warm start. Then the other order.
4. **One meaning, two channels.** After both are learned, do the number 3
   and the symbol `3` set the same hidden neurons going? Report the overlap
   against the overlap of 3 with other digits.
5. **A real stream, only if steps 1 to 4 are done.** Show the symbols one
   at a time and ask for the next symbol at the end. This task cannot be
   done without remembering earlier symbols, so delayed connections are
   justified here; use network 0.3's `run_stream`. Report what it costs
   against the fixed-position version.
6. **Held-back sums.** Train on some sums and test on others. Report
   accuracy beside the two baselines in `swarm/ROUND6.md`.

## What to hand back

- A handoff at `swarm/agents/streams/handoff.md` in full sentences. Include
  a small table or picture of the digit vectors.
- Each experiment registered before it runs, with a prediction, and
  reported with a verdict.
- How sure you are, and one command under ten minutes that would most
  quickly show you wrong and accepts other seeds.
- A short proposal, on the board, for how a symbol channel and an embedding
  should be written in `wiki/Formal definitions.md`.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
