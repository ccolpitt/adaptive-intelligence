# Brief, round eight: `hearing`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND8.md`,
then `wiki/Channels and shared outputs.md`, section 5 of
`wiki/From skills to language.md`, findings K6 and L3 in
`wiki/Findings.md`, and `swarm/agents/perception/handoff-round7.md`.
**Your name on the board:** `hearing`. **Your folders:**
`growing_networks/work/hearing/` and `swarm/agents/hearing/`. Use numpy,
and torch if you need it (it is installed); do not install anything.
**Your processor core:** logical core 5 only. **Time:** 150 minutes.

## Background

The project owner wants each sense to have its own ladder of tasks, from
trivial upward, and wants the ladders joined, so that a meaning is
experienced as well as named: "help me learn how to listen. What notes are
loud and soft? What are from one vs. many things? What are simple songs?
What are fast and slow?"

Seeing has had three rounds. Hearing has had none. From seeing, three
things are known that should shape this work. A reader placed in front of
a part that already knows a number task gives that task's answer with no
new labels (counting lines, then "which has more": 93.5%). The form of the
answer decides what can be answered unseen (one number, not one output per
count). And easier tasks first has not yet made a harder task cheaper.

## The question

> **Can a small network learn a first ladder of hearing tasks from sound
> made by code, and does counting sounds join the number tasks the project
> already has, as counting lines did?**

## What to do, in order

Make the sounds by code: short clips (a fraction of a second at a low
sample rate is enough) of pure tones, with varied loudness, pitch, start
time and a little noise. Say exactly how a clip is given to the network
(raw samples, or energy in a few frequency bands over time) and why. Write
the channel down in the style of the picture channel proposal in
`wiki/Formal definitions.md`.

1. **The first rungs**, each with clips needed to reach 99% on unseen
   clips: sound or silence; loud or soft; high or low; one tone or two at
   once; rising or falling.
2. **Counting beeps.** Clips with 1 to 7 beeps at varied times and
   pitches. The answer is the count, as one number. Clips needed; accuracy
   on a count held back from training; beside the two baselines of
   `swarm/ROUND6.md`.
3. **Fast or slow.** Clips of evenly spaced beeps; the answer is the rate.
   Then "which of two clips is faster", by placing the rate reader in
   front of a part that knows "less" on numbers, with no labelled pairs.
4. **Join to seeing and number.** The number 3, three beeps, and (if you
   can import round seven's picture code from
   `.worktrees/perception/perception/counting.py` without changing it)
   three lines: train one network to name the count from each. Does the
   hidden activity for a count in one channel pick out the same count in
   another? Round seven's figure for seeing channels was 49% against a
   chance of 14%.
5. **A simple tune.** Three-note tunes from a small set of notes. Same or
   different from a reference tune; and the same tune moved up in pitch,
   which a listener hears as the same. Report what the network does with
   the moved tune without being taught.
6. **Does the ladder help?** Teach the first rungs, then counting beeps,
   with weights left open, against counting from nothing and against rungs
   with shuffled answers.

## What to hand back

- `swarm/agents/hearing/handoff.md` in full sentences, with a table of
  task against clips needed.
- Each experiment registered before it runs and reported with a verdict.
- The channel proposal, posted on the board.
- How sure you are, and one command under ten minutes that accepts other
  seeds and would most quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
