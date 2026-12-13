# Brief, round six: `perception`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND6.md`,
then `swarm/agents/perception/handoff-round5.md`,
`wiki/Channels and shared outputs.md`, section 5 of
`wiki/From skills to language.md`, and section I of `wiki/Findings.md`.
**Your name on the board:** `perception`. **Your folders:** the working
copy `.worktrees/perception` (branch `swarm/perception`; commit there,
never push, never commit weight files) and `swarm/agents/perception/`. An
earlier agent with your name worked here; build on its files, do not
overwrite results.
**Your processor cores:** logical cores 11 and 12 only. **Time:** 150
minutes.

## Background

The project owner wants seeing built from the bottom: "recognize light from
dark, recognize high contrast from low contrast. Recognize colors.
Recognize shapes. Recognize shapes and colors at the same time. Recognize
shapes that fit together. Basically, how do we work towards object
recognition?" The owner also suggested joining seeing to number early:
"recognize a single line for 1, two lines for 2, three for three". And the
owner wants a meaning to be experienced as well as named: the same idea
reached through more than one sense.

Round five found three things. A reader that first finds the board reads
it anywhere in the picture. A digit reader joined to a part that already
knows "equal" and "less than" on symbols answered 98.4% of pictured pairs
with no pair labels, which is the first case of a seeing skill joined to a
symbol skill. And a curriculum of four patch tasks (edge, edge direction,
disc or hole, bright or dim) did not make board reading cheaper; the tasks
may have been too easy to carry anything. Noise and lighting break the
reader, and it was never trained on them.

## The question

> **Does a seeing ladder that ends in counting join the number tasks the
> project already has, so that a picture of three lines and the number 3
> set the same neurons going? And can the reader be made to survive noise
> and lighting?**

## What to do, in order

1. **Counting from pictures.** Small pictures holding 1 to 7 lines (then
   dots, then mixed shapes), at varied positions, lengths and brightness.
   The answer is the count, in the number code the task ladder uses. Report
   pictures needed to reach 99% on unseen pictures, and what happens on
   counts or shapes held back from training, beside the two baselines in
   `swarm/ROUND6.md`.
2. **Join it to arithmetic with no new labels.** Put the counting reader in
   front of a part that already knows "less", "equal" and "add" on numbers.
   Does "which picture has more lines" work with no labelled pairs, as the
   digit join did? Report against a body taught from pair labels alone.
3. **One meaning, several channels.** For the number 3 given as a number,
   as three lines, as three dots and as the pictured digit 3: which hidden
   neurons fire, and how much do the sets overlap, against the overlap
   between 3 and other numbers? This is the owner's test of a meaning that
   is experienced as well as named. Say plainly what was found, including
   if the answer is "they share only the last layer".
4. **The lower rungs, measured honestly.** Light or dark; high or low
   contrast; edge and its direction; shape; brightness standing in for
   colour, or colour as extra planes if cheap. For each, pictures needed.
   Then test whether learning the lower rungs first makes counting need
   fewer pictures, with the control that the lower rungs had shuffled
   answers. Round five's version of this test was negative; make the rungs
   harder than last time and say how.
5. **Noise and lighting.** Train the board reader, or the counting reader,
   on pictures with varied noise, brightness and contrast, and report the
   same break table as round five (cell size, noise 0.3, brightness plus
   and minus 0.3, contrast 0.3).
6. **If time remains:** two pictures a moment apart, and "what moved",
   joined to counting ("how many moved").

## What to hand back

- A handoff at `swarm/agents/perception/handoff-round6.md` in full
  sentences, with the tables.
- Each experiment registered before it runs, with a prediction, and
  reported with a verdict.
- How sure you are, and one command under ten minutes that would most
  quickly show you wrong and accepts other seeds.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
