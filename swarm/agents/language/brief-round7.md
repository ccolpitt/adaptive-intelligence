# Brief, round seven: `language`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND7.md`,
then finding K2 in `wiki/Findings.md`, `swarm/agents/streams/handoff.md`,
and sections 1 and 2 of `wiki/From skills to language.md`.
**Your name on the board:** `language`. **Your folders:**
`growing_networks/work/arith_language/` and
`swarm/agents/language/round7/`. An earlier agent named `language` worked
on the formal language for writing rules, in `growing_networks/work/language/`
and `swarm/agents/language/`; that is a different subject, so leave those
files alone. You may import code from `growing_networks/work/streams/`; do
not change files there.
**Your processor core:** logical core 4 only. **Time:** 150 minutes.

## Background

The project owner wants this system to grow toward language: "next token
prediction should be one of many tasks". Round six ran the first test.
Number tasks on the digits 0 to 7 were shown as symbols, and each digit
symbol got a short learned vector (an embedding).

- The digit vectors lined up in order of value for tasks that need order
  ("less" 0.97, "add" 0.81) and not for "equal" (-0.05).
- Shown as symbols after being learned as numbers, the tasks needed no new
  hidden neurons.
- Trained from symbols alone, the network could not answer a sum it had
  not seen (0.08 to 0.15, chance). Symbols fitted onto a network that
  already knew numbers answered about half (0.47 to 0.62), which is still
  below the simple rule "a + b equals b + a" (0.59 to 0.64).

Each task there had its own network run. Language is one network, many
kinds of sentence, one set of symbol vectors.

## The question

> **Can one network learn a small language of arithmetic by predicting the
> next symbol, and does what one kind of sentence teaches make another kind
> cheaper to learn or better on sentences never seen?**

## What to do, in order

Keep it small: digits 0 to 7 (or 0 to 9), a handful of sentence kinds, for
example `3 < 5 = T`, `3 + 4 = 7`, `5 - 2 = 3`, `next 3 = 4`, `max 3 5 = 5`.
The task is to give the last symbol. Cross-entropy, Adam, one shared set
of symbol vectors, symbols at fixed positions (no memory needed, so no
delayed connections; say so).

1. **One network, all sentence kinds.** Size, steps and compute to get
   every sentence right, against one network per sentence kind. This is
   the milestone ratio for this language.
2. **Does one kind help another?** Teach "less" first, then "add". Since
   "less" orders the digit vectors, does "add" then need fewer steps, and
   does it answer more held-back sums? Use the shuffled-answer control.
   Try each pair of kinds and report which help which.
3. **Held-back sentences.** Hold back a third of the sentences of each
   kind. Report accuracy beside: the commonest answer; the nearest trained
   sentence; and for sums, "a + b equals b + a". The round-six figure to
   beat from symbols alone is 0.15.
4. **What the vectors hold.** After training on all kinds, are digit
   vectors ordered? Do operator symbols sit apart from digits? Give a
   small table or picture.
5. **A new symbol.** After training on digits 0 to 7, add the symbol `8`
   and show it in a few "less" and "next" sentences only. Can the network
   then do sums with 8? This is the smallest test of learning a word from
   how it is used.
6. **Only if steps 1 to 5 are done:** the same sentences one symbol at a
   time, predicting every next symbol, with delayed connections (network
   0.3, `run_stream`). This task needs memory of earlier symbols, which is
   the reason delays are allowed here.

## What to hand back

- `swarm/agents/language/round7/handoff.md` in full sentences, with tables.
- Each experiment registered before it runs and reported with a verdict.
- How sure you are, and one command under ten minutes that accepts other
  seeds and would most quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
