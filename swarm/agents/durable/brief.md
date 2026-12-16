# 20261216 Brief, round twelve: `durable`

**Read first:** `swarm/ROUND12.md` and everything it tells you to read.
Then findings E1, M7, K3 and P2 in `wiki/Findings.md`,
`swarm/agents/selfpaced/handoff.md`, and
`growing_networks/work/selfpaced/sp.py`.
**Your name on the board:** `durable`. **Your folders:**
`growing_networks/work/durable/` and `swarm/agents/durable/`. You may
import code from `growing_networks/work/selfpaced/`, `chooser/` and
`taskbank/`; do not change or write files there.
**Your processor core:** logical core 1 only. **Seeds:** 12100 to 12199.
**Time:** 150 minutes.

## Background

Round eleven built a self-paced learner (finding P2). It is handed a set
of tasks and a small network, and follows five rules: choose the open
task whose loss is falling fastest; every 25 steps test every task it
believes it has learned; train again only a task a test found wrong (a
**slip**); add 4 neurons when the open tasks stop improving; give up on a
task after 3 additions of neurons that did not help.

The project owner asked two things about it.

- "Another investigative task is to see whether exposing the network to
  already-mastered tasks makes the network less likely to forget." (In
  this project's words: tasks already learned.)
- "There are a lot of magic numbers in the self-paced agent. Did you test
  the hyperparams?" The agent tried three values each of the number of
  neurons added, the stall window and the test period, and two step
  sizes. The give-up numbers and the share of random choices were never
  varied.

The owner also said: "We need to care about the durability of the
learning." **Durability** and **relearning saving** are defined in
section 2a of `wiki/Formal definitions.md`.

## The question

> **Does showing a network tasks it has already learned make it less
> likely to forget them later, at what cost in exposures, and which of
> the self-paced learner's hand-set numbers actually matter?**

## What to do, in order

1. **Arms, on the self-paced learner.** (a) Practice only on a task a
   test found wrong (today's rule). (b) Every learned task is shown again
   a little, at a fixed interval. (c) The interval grows each time a task
   is found still right (spaced showing). (d) A task is trained for a set
   number of extra steps past "every question right" before it is counted
   as learned. (e) No tests and no practice at all, as the control that
   shows how much is forgotten. Make each a rule inside the learner.
2. **Tasks.** The 16-task ladder, and at least 24 tasks from the task
   bank in order C (mixed across skills; `wiki/The task bank.md`
   section 5). Ten random starts for each arm.
3. **Measure.** Slips per task learned later. Exposures and compute in
   all. Then, for the first half of the tasks: teach the second half with
   no tests and no practice, and report durability (the share of
   questions still right) and relearning saving (how much cheaper the
   task is to learn again). Say which arm gives the most durable learning
   for each exposure spent.
4. **The hand-set numbers.** List every one in the learner. Halve and
   double each in turn, on the ladder, 5 random starts. Report the change
   in compute, in exposures and in tasks learned. Name the numbers that
   matter and the ones that do not.
5. **Fewer numbers.** Replace the two that matter most by something the
   learner measures for itself (for example: test more often while slips
   are frequent). Report whether the learner is as good.

## What to hand back

- `swarm/agents/durable/handoff.md`, dated in its title. Sections: the
  plain answer; the arms, exactly; the table of arms against slips,
  durability, relearning saving, exposures and compute; the table of
  hand-set numbers; the rule of no outside hands; the rule that tasks
  must be true; how sure you are; the command that would show you wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
