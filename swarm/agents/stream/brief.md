# Brief, round eight: `stream`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND8.md`,
then findings K2 and L1 in `wiki/Findings.md`,
`swarm/agents/language/round7/handoff.md`,
`swarm/agents/streams/handoff.md`, and sections 1 and 2 of
`wiki/From skills to language.md`.
**Your name on the board:** `stream`. **Your folders:**
`growing_networks/work/stream/` and `swarm/agents/stream/`. You may import
code from `growing_networks/work/arith_language/` and `streams/` (note the
final s: that is round six's folder); do not change files there.
**Your processor core:** logical core 4 only. **Time:** 150 minutes.

## Background

The project owner wants next-token prediction to be one of the skills of
this system. Two rounds have shown arithmetic sentences such as `3 + 4 = 7`
to a network with every symbol at a fixed position, and asked only for the
last symbol. That needs no memory. A language model does something
harder: it reads one symbol at a time and predicts each next symbol.

Round six made one small step: a single task read as a stream, with
delayed connections (a connection that carries a neuron's value from an
earlier step), was learned on 10 of 10 runs at 2.4 to 3 times the compute
of fixed positions. Round seven's agent did not reach the stream step for
the five-kind language.

Reading a stream cannot be done without remembering earlier symbols, so
this is a task for which the project's rule allows delayed connections.

## The question

> **Can one network learn the five kinds of arithmetic sentence by reading
> one symbol at a time and predicting the next, and what does remembering
> cost against seeing the whole sentence at once?**

## What to do, in order

Sentences as in round seven: `a < b = T`, `a + b = c`, `a - b = c`,
`next a = b`, `max a b = c`, digits 0 to 7, one shared learned vector per
symbol. Use network 0.3 (`run_stream`) if it is fast enough; private code
is allowed if you say so.

1. **The smallest memory that works.** Which delayed connections are
   needed? Try: each hidden neuron keeps its own last value; hidden neurons
   read all hidden neurons' last values; a window of the last k inputs with
   no hidden memory. Report size, steps and compute for each to get the
   last symbol of every sentence right.
2. **Predict every next symbol, not only the last.** Most positions cannot
   be predicted exactly (the first digit is free), so report the loss at
   each position against the best possible, and the accuracy at the
   positions that are determined.
3. **The cost of remembering.** Compute against the fixed-position network
   of round seven for the same sentences, and what the extra pays for.
4. **Held-back sentences.** A third held back. Round seven: 0.04 with room,
   0.42 squeezed. Does reading as a stream change this? Try squeezed sizes.
5. **Longer sentences.** Add `a + b + c = d` after training on two-term
   sums. Fixed positions cannot even represent this without new inputs; a
   stream can. Does it answer any, and does it learn them faster than from
   nothing?
6. **Can a growth rule find the memory?** Start with no delayed
   connections and let a rule add ordinary or delayed connections when
   learning stalls, scored on loss fall per unit of work. Does it add
   delays where they are needed?

## What to hand back

- `swarm/agents/stream/handoff.md` in full sentences, with tables.
- Each experiment registered before it runs and reported with a verdict.
- How sure you are, and one command under ten minutes that accepts other
  seeds and would most quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
