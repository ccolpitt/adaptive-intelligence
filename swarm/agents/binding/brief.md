# Brief, round eight: `binding`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND8.md`
(in the main folder), then findings L3, L2 and K5 in `wiki/Findings.md`,
`swarm/agents/perception/handoff-round7.md` and
`swarm/agents/products/handoff.md`.
**Your name on the board:** `binding`. **Your folders:** the working copy
`.worktrees/perception` (branch `swarm/perception`; commit there, never
push, never commit weight files) and `swarm/agents/binding/`. Agents named
`perception` worked in that working copy before you; build on their code
(`perception/`, `experiments/exp_097` to `exp_101`), do not overwrite
results, and number your experiments from exp-110.
**Your processor cores:** logical cores 6 and 7 only. **Time:** 150
minutes.

## Background

Round seven showed pictures of one object with one of four shapes and four
colours, and held back some pairs (a red triangle is never shown).

- A network with a shape output and a colour output named the colour of a
  never-shown pair (99%) but not its shape (9%). The shape output had
  learned to use colour as a hint, because each colour came with only some
  shapes.
- Giving the shape output a picture with the colour removed fixed it: 87%
  of never-shown pairs fully right. But a person chose that separation.
- With two objects and the question "what colour is the triangle?", a
  softmax group (an activation function over a group of neurons whose
  outputs add up to one) needed a third of the pictures. On pictures where
  both objects were never-shown pairs, every network scored below chance.

The project owner wants object recognition built up from parts, and wants
structure to arise, not be designed.

## The question

> **Can a network find for itself the separation that lets it name a
> shape-and-colour pair never shown, and bind the right colour to the
> right shape when two unseen pairs are in one picture?**

## What to do, in order

1. **Pressures that might produce the separation without designing it.**
   On the one-object task with pairs held back, try: a squeezed shape path
   (few neurons, weight decay; round seven found squeezing gives rules); a
   cost that makes the shape output's hidden activity unable to predict
   colour; training with the colour of each picture changed at random
   while the shape answer stays; a gate per output that closes inputs it
   does not need, with a cost on open gates. Report never-shown pairs both
   right, and trained pairs, for each. Four runs. Say for each what was
   designed and what was found.
2. **Does the found separation look like the designed one?** For the best
   arm, which inputs the shape output ends up reading.
3. **How many pairs must be shown?** With 4 by 4 pairs, and then 6 by 6:
   accuracy on never-shown pairs against the number of pairs trained.
4. **Two objects, unseen pairs.** Apply the best separation to "what
   colour is the triangle?" with a softmax group. Round seven scored 2%
   when both objects were never-shown pairs. Does the separation fix
   binding?
5. **A third property.** Add size (small or large). Hold back triples.
   Does the method extend, and does the cost grow with the number of
   properties or with the number of combinations?
6. **Join to number.** "How many red things?" on pictures with several
   objects, by putting a colour reader in front of the counting reader of
   round six, with the answer as one number.

## What to hand back

- `swarm/agents/binding/handoff.md` in full sentences, with the tables.
- Each experiment registered before it runs and reported with a verdict.
- A commit of your code in the working copy.
- How sure you are, and one command under ten minutes that accepts other
  seeds and would most quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
