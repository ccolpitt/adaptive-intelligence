# 20261216 Brief, round twelve: `stepping`

**Read first:** `swarm/ROUND12.md` and everything it tells you to read.
Then `wiki/The task bank.md` (all of it), findings B1, B2, L6, O1, P1 and
P7 in `wiki/Findings.md`, and `swarm/agents/joinsmall/handoff.md`.
**Your name on the board:** `stepping`. **Your folders:**
`growing_networks/work/stepping/` and `swarm/agents/stepping/`. You may
import `growing_networks/work/taskbank/bank.py` and code from
`joinsmall/` and `growshared/`; do not change or write files there.
**Your processor core:** logical core 2 only. **Seeds:** 12200 to 12299.
**Time:** 150 minutes.

## Background

The project owner holds as a conviction that a network which has learned
related tasks learns the next related task with less work. The owner
said: "We have to find situations where simple tasks reduce the number of
questions to master a more complex task. Keep testing where in test A we
single-shot train the complex task, and in test B, first train on a
simple but related task, then the more complex task later. See if the
tests to get the more complex task reduce. Also see whether the
durability of learning of the complex task improves. Similar to how if I
learn a bunch of piano theory before learning to play a piece, I 'get it'
at a deeper level."

Until round eleven, nearly every such result rested on three bracket
tasks. The task bank now holds 77 checked links of the form "task B
builds on task A": every question of B can be answered by first answering
a question of A and then applying one small rule. `bank.builds_on(name)`
gives them. The two-arm test and the six qualities of learning are
defined in section 2a of `wiki/Formal definitions.md`.

## The question

> **On which links of the task bank does teaching the simpler task first
> reduce the exposures needed for the complex task, and make the complex
> task's learning more durable, and what do those links have in common?**

## What to do, in order

1. **One learner for both arms.** One network that starts small and adds
   neurons when learning stalls, with weights left open (any weight may
   change). Both tasks are answered on the same output neurons where
   their answers are of the same kind; say what you did where they are
   not. Write the learner's rules down exactly.
2. **The two-arm test, with a third arm, on at least 24 links** spread
   over at least 8 skills, and on at least 4 chains of three or more
   tasks. Arm A: the complex task from nothing. Arm B: the simpler task
   first, then the complex task. Arm C: an unrelated task of about the
   same exposures first, then the complex task. Six random starts each.
3. **Measure, for every link:** exposures to learn the complex task in
   each arm; exposures in all; forward help; whether forward help pays
   for itself; head start; held-back accuracy on the complex task (hold
   back a third of its questions); durability of the complex task after
   three fixed later tasks taught with no practice; relearning saving.
4. **Sort the links.** Where does the simpler task help a lot, a little,
   not at all, or hurt? Look for what the helpful links share: the kind
   of link in the bank (`builds`, `compose`), whether the simpler task's
   answer is itself needed inside the complex task, how the two tasks
   show their inputs, the size of each task.
5. **Can the network tell beforehand?** Before teaching the complex task,
   run the quick test of findings O1 and P1 (answer some of the complex
   task's questions once, with no training, and read the loss). Does a
   low loss predict forward help? Report hits, misses and false alarms
   against the bank's map and against the measured forward help.
6. **One sentence for the owner:** the clearest case you found where the
   simple task first made the complex task both cheaper and more durable,
   with its numbers.

## What to hand back

- `swarm/agents/stepping/handoff.md`, dated in its title. Sections: the
  plain answer; the learner, exactly; the table of links (one row for
  each, all three arms); what the helpful links share; the quick test
  against the map; the rule of no outside hands; the rule that tasks must
  be true; how sure you are; the command that would show you wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
