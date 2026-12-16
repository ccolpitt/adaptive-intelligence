# 20261216 Brief, round twelve: `outputs`

**Read first:** `swarm/ROUND12.md` and everything it tells you to read.
Then findings D5, J4, L3, J6 and P4 in `wiki/Findings.md`,
`wiki/Channels and shared outputs.md`,
`swarm/agents/nohands/handoff.md` section 4, and
`wiki/The task bank.md` sections 1 and 6.
**Your name on the board:** `outputs`. **Your folders:**
`growing_networks/work/outputs/` and `swarm/agents/outputs/`. You may
import `growing_networks/work/taskbank/bank.py`; do not change or write
files there.
**Your processor core:** logical core 8 only (it shares a real core with
another agent, so keep your runs short). **Seeds:** 12700 to 12799.
**Time:** 150 minutes.

## Background

In almost every experiment so far, the program reads the answer from
neurons it picked by the task's name. Round eleven's audit found this to
be the commonest break of the rule of no outside hands (finding P4). On
15 December 2026 the project owner set a new goal:

"One gap seems to be that the task itself gives information about the
output. A new goal should be that the network itself recommends which
output should be used. For example, if I get a task to jump, I send
outputs to my legs. If I get a task to add numbers, I'll think about the
answer and write it down or say the answer... I (the agent) decide what
the output looks like. In a future version of the network, the evaluator
will need to know the set of semantic forms an acceptable answer can
take. For example, in the math example, we can start with a neuron that
outputs a single integer or float, or in the far future we can have it
show a count of 'fingers', say a number, or write a number... the network
itself needs to understand the semantics of the question and answer, and
choose how to communicate the answer."

One earlier result points the same way: a network that gave its answer as
a single number could give a count it had never been shown (finding L3).

## The question

> **Can a network choose for itself which form of output gives its
> answer, when an evaluator knows only which forms are acceptable for
> each task and never tells the network which neurons to use?**

## What to do, in order

1. **Output channels**, all present on the network at all times. A
   **channel** is a named group of output neurons with one way of being
   read. Start with: one **number** neuron (read as a whole number or a
   decimal); a row of **finger** neurons (the answer is how many are on);
   one **yes-or-no** neuron; one **action** pair (left or right). Beside
   them, one "I am answering here" neuron for each channel. The network's
   answer is whatever is on the channel whose "answering here" neuron is
   highest. The choice is the network's own.
2. **The evaluator.** For each task it holds the set of acceptable forms
   (for a sum: a number, or fingers; for "is a less than b": yes-or-no;
   for a push: an action). It marks a question right when the network
   answered on an acceptable channel and the value is right. It never
   says which channel to use. Write down exactly what training signal the
   network gets, and how that signal is made without telling it the
   channel.
3. **Does the network learn to choose?** Tasks from the task bank with
   number answers, yes-or-no answers and an action answer, 8 to 12 on one
   network, taught with the question and an instruction that describes
   the task. Report tasks learned, the channel chosen for each task, and
   exposures to learn, against the same tasks with the channel fixed by
   the program. Six random starts.
4. **When two forms are acceptable, which does it choose**, and which is
   learned in fewer exposures? Which answers held-back questions better?
5. **A task it was not taught.** Hold back some tasks. From the
   instruction alone, does the network choose an acceptable kind of
   output for them?
6. **A proposal** for `wiki/Formal definitions.md`: the exact definitions
   of channel, acceptable form, and the evaluator, in one short section.

## What to hand back

- `swarm/agents/outputs/handoff.md`, dated in its title. Sections: the
  plain answer; the channels and the evaluator, exactly; the training
  signal; the tables; the proposed definitions; the rule of no outside
  hands (answer the ten questions); the rule that tasks must be true; how
  sure you are; the command that would show you wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
