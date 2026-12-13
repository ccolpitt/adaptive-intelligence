# Brief, round nine: `attend`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND9.md`,
then findings M1, M2, K5 and L2 in `wiki/Findings.md`,
`swarm/agents/stream/handoff.md`, `swarm/agents/products/handoff.md`, and
section 2 of `wiki/From skills to language.md`.
**Your name on the board:** `attend`. **Your folders:**
`growing_networks/work/attend/` and `swarm/agents/attend/`. You may import
code from `growing_networks/work/stream/` (singular), `arith_language/`,
`products/` and `pointer/`; do not change or write files there.
**Your processor core:** logical core 3 only. **Time:** 150 minutes.

## Background

The project owner asked whether this road can lead to the attention used
in language models, and wants it to arise as far as possible, not be built
in.

Three facts are in hand. A network reading the arithmetic language one
symbol at a time does best with a window of its last few inputs, which is
what a language model's context is. Trained on two-term sums it answered
no three-term sums. And on the pointer task, a softmax group (a group of
neurons whose outputs add up to one) with one small scoring circuit reused
at every position answered pairings never shown at 1.00, where every
other network scored 0.00; a rule chose that part by itself when it was
scored on held-back questions.

An attention head is that same part pointed at the window: for each
earlier symbol, a score from a product of two vectors; the scores made
into shares that add up to one; the earlier symbols' contents passed along
in those shares; the same circuit at every position.

## The question

> **Does a softmax group over the recent symbols, with one scoring circuit
> reused at every position, let a network that learned short arithmetic
> sentences answer longer ones and sentences never shown, where a plain
> window could not?**

## What to do, in order

Sentences as in rounds seven and eight (digits 0 to 7, five kinds), one
symbol at a time, shared symbol vectors. Say plainly what you build by
hand; this round the part is offered ready-made and the question is what
it buys.

1. **The part.** One attention step over the window: scores from a
   product of a query (from the current position) and a key (from each
   earlier symbol and its position), a softmax over the window, a weighted
   sum of the earlier symbols' vectors. Write its forward pass and
   gradient exactly and check the gradient against a finite difference.
   Count its multiplications and stored numbers.
2. **Does it learn the language?** Size, steps and compute to get every
   training sentence right, against round eight's window network (1.14
   times fixed positions).
3. **Held-back sentences.** A third held back. Round eight: 0.03 with
   room, 0.28 squeezed. Report for the attention network at several
   sizes, grown from small with weight decay as `swarm/ROUND9.md` asks.
4. **Longer sentences.** Train on two-term sums, test on three-term sums
   `a + b + c = d`. Round eight answered none. Then train on a few
   three-term sums and test on the rest. A position code that can extend
   to a longer sentence is needed; say which you used.
5. **What the shares look like.** For a sum, which earlier symbols get
   the weight when the answer is predicted? A small table.
6. **Was reuse at every position needed?** The same network with separate
   scoring weights per position. Round seven found reuse was what carried
   to unseen pairings.
7. **Could a rule have chosen it?** Offer a growth rule the window
   network's ordinary neurons and this attention step, scored with a slice
   of training sentences set aside. Does it pick the attention step?

## What to hand back

- `swarm/agents/attend/handoff.md` in full sentences, with tables.
- Each experiment registered before it runs and reported with a verdict.
- A short proposal on the board for how this part should be written in
  `wiki/Formal definitions.md`.
- How sure you are, and one command under ten minutes that accepts other
  seeds and would most quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
