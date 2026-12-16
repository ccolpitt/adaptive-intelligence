# 20261216 Brief, round twelve: `exposures`

**Read first:** `swarm/ROUND12.md` and everything it tells you to read.
Then `wiki/The task bank.md` sections 1, 5, 6 and 7,
`swarm/agents/taskbank/handoff.md`,
`growing_networks/work/taskbank/measure.py`, findings B1, O2 and P6 in
`wiki/Findings.md`, and `swarm/agents/growrules/handoff.md`.
**Your name on the board:** `exposures`. **Your folders:**
`growing_networks/work/exposures/` and `swarm/agents/exposures/`. You may
import `growing_networks/work/taskbank/bank.py` and code from
`growrules/` and `growprune/`; do not change or write files there.
**Your processor core:** logical core 0 only. **Seeds:** 12000 to 12099.
**Time:** 150 minutes.

## Background

The project owner said: "We should be learning the tasks super fast. A
baby probably learns tasks like these by being shown a task tens of
times. Are we getting close? ... See how low a learner can get: the
fewest number of exposures to get the answers right."

An **exposure** is one showing of one question, with its right answer,
during learning. Today one training step shows every question of the task
once. Measured that way, a task learned alone needs 10 to 30 showings of
each question for the 15 easiest of 100 tasks, 295 for the middle task,
and 500 to 1,450 for the calculator and the bracket tasks. So we are near
the owner's aim only on the easiest tasks.

"Exposures" can be counted in two ways, and you must report both:

- **showings of each question**: how many times the same question is
  shown before every question is right;
- **different questions shown**: how many of the task's questions the
  learner has to see at all before it answers every question right,
  including the ones it was never shown.

## The question

> **How few exposures can a learner need before it answers every question
> of a task right, for the easy and the middle tasks of the task bank,
> and what lowers the number?**

## What to do, in order

1. **A fixed set of 30 tasks** from the bank: the 12 easiest, 12 from the
   middle, and 6 hard ones (include `n_add`, `add3`, `c_all_ops`, `B1`,
   `B2`). Reproduce today's figures with the bank's own measure. Say
   exactly how you count an exposure.
2. **What lowers showings of each question, for a task learned alone.**
   Try, one at a time and then the best together: the size of the step
   and the method that takes it (Adam at several rates; plain steps with
   a search along the step; a method that uses curvature, since these
   networks are tiny); the loss; how the first weights are chosen;
   starting a new neuron lined up with the remaining error (finding O2);
   how a number is shown to the network (one value, the ordered code, one
   input for each value); showing only the questions still answered
   wrong. For each, report showings of each question, total exposures,
   compute, and the number of hidden neurons. Do not buy fewer exposures
   with a much larger network without saying so.
3. **Different questions shown.** For tasks with a rule (comparisons,
   sums, counting), find the smallest share of the questions that must be
   shown for every question, shown or not, to be answered right. Report
   held-back accuracy as the share shown falls.
4. **The floor.** For each of the 30 tasks, the lowest figure you
   reached, and what reached it. Say plainly which tasks are at "tens",
   which are not, and what seems to stand in the way.
5. **A proposal** for how every later experiment should count and report
   exposures, in one paragraph, for `wiki/Formal definitions.md`.

## What to hand back

- `swarm/agents/exposures/handoff.md`, dated in its title. Sections: the
  plain answer; how an exposure is counted; the table of 30 tasks (today,
  best found, what did it); what lowers exposures and by how much; the
  rule of no outside hands; the rule that tasks must be true; how sure
  you are; the command that would show you wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
