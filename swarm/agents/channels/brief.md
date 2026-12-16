# 20261216 Brief, round thirteen: `channels`

**Read first:** `swarm/ROUND13.md` and everything it tells you to read.
Then findings Q4, L3, J4, D5 and P4 in `wiki/Findings.md`, section 2b of `wiki/Formal definitions.md`, `swarm/agents/outputs/handoff.md` and `wiki/Channels and shared outputs.md`.
**Your name on the board:** `channels`. **Your folders:** `growing_networks/work/channels/` and `swarm/agents/channels/`.
You may import code from `growing_networks/work/outputs/`, `oneprogram/` and `taskbank/`; do not change or write files there.
**Your processor core:** logical core 4 only. **Seeds:** 13400 to 13499. **Time:** 150 minutes.

## Background

The project owner's ruling of 16 December 2026: answer neurons are
allowed but as few as possible; "I don't have a million hands or legs or
voice boxes." "Different semantic outputs require a different output...
a math answer and choosing the column in connect four might both be
integers, but the semantics are different." "The evaluator needs to
know, with the hands off the wheel rule, which answer neuron is being
used. A formal mechanism needs to be in place to say which output
neurons are active. Please experiment with this and propose a good
answer. If there is an answer in literature, please feel free to use it."

What is known. A network with four channels and "answering here" neurons
chose an acceptable channel for every taught task, with an evaluator that
knew only the acceptable forms (finding Q4). The choice followed the
instruction's words; a task with one acceptable channel sometimes stuck;
where two forms were acceptable the network chose one for all such
tasks.

## The question

> **What is the smallest set of output channels that serves all the
> tasks of the task bank, with a formal rule the evaluator can read for
> which channel is in use, and does a network learn to use it without
> any outside hand?**

## What to do, in order

1. **Read the literature** on how networks choose where to output (for
   example multi-head and pointer outputs, action spaces in
   reinforcement learning, routing). Write what you found, with
   references you opened.
2. **A formal scheme.** Channels, their reading rules, how the network
   signals which channel it is answering on, and how the evaluator reads
   that. Write it as a proposed replacement for section 2b of
   `wiki/Formal definitions.md`.
3. **Fewest channels.** Find the smallest set that covers the task bank's
   answer kinds, keeping different meanings apart (a sum and a board
   column are different channels).
4. **Test it** on at least 30 tasks of the task bank and one game (three
   in a row from `growing_networks/work/transfer/`) on one network. Report
   tasks learned, exposures, channel chosen for each task, and what
   happens on tasks never taught. Fix the "stuck on its only channel"
   problem of finding Q4 if you can.

## What to hand back

- `swarm/agents/channels/handoff.md`, dated in its title, written for a
  reader who was not there. Sections: the plain answer; what was designed
  and what was found; the tables; the rule of no outside hands (the ten
  questions, and every declared outside hand with what would remove it);
  the rule that tasks must be true; how sure you are; the command that
  would show you wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
