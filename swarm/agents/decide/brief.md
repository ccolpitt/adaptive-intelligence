# Brief, round eight: `decide`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND8.md`,
then findings L4, L5 and L6 in `wiki/Findings.md`,
`swarm/agents/unrelated/handoff.md`, `swarm/agents/router/handoff.md` and
`swarm/agents/ladder16/handoff.md`.
**Your name on the board:** `decide`. **Your folders:**
`growing_networks/work/decide/` and `swarm/agents/decide/`. You may import
code from `growing_networks/work/unrelated/`, `router/`, `ladder16/` and
`milestone/`; do not change files there.
**Your processor core:** logical core 0 only. **Time:** 150 minutes.

## Background

Round seven found two extremes.

- **Share everything** (weights left open, lessons on old tasks). For
  nested tasks this costs 0.8 times separate networks. For different
  operations on the same numbers it costs 4.7 times at 4 tasks and 49 times
  at 16.
- **Separate everything** (a hard gate per task, neurons that old tasks
  use frozen). This costs about 1.2 times separate networks per question
  whatever the tasks, and needed no lessons to keep old tasks.

Neither is the learner the project wants. That learner would reuse neurons
where a new task builds on old ones, and take fresh, protected neurons
where it does not.

## The question

> **Can one learner that chooses, for each new task, between reusing
> existing neurons and taking fresh protected ones stay at or below the
> compute of separate networks for nested tasks, unrelated tasks and a mix
> of both?**

## What to do, in order

Use the task families of `unrelated` (nested bracket tasks; different
operations on the same numbers; four different skills) and its way of
tuning both sides.

1. **Both extremes in one code base**, on those families at 4 and 8 tasks,
   so that the two are measured on the same count. Confirm the round-seven
   figures roughly.
2. **A hybrid learner.** For a new task: old neurons may be read (and, as
   an arm, changed); new neurons may be added; neurons that old tasks rely
   on can be protected by freezing their incoming weights. The learner
   chooses how much to reuse. Try at least these ways of choosing: (a)
   always read everything old, frozen, and add new neurons as needed; (b) a
   short trial of each option, judged by loss fall per unit of work, as the
   repaired growth rule of finding L2 does; (c) start by reusing and switch
   to fresh neurons when old tasks start to slip.
3. **The ratio as tasks are added**: 2, 4, 8 and 16 tasks, for each
   family and for a mixed sequence (nested tasks interleaved with unrelated
   ones). Ten seeds not used for tuning. The aim is at or below 1 for
   unrelated tasks and below 1 for nested ones, and flat or falling as
   tasks are added.
4. **What did it choose?** For each task, how many old neurons it reused
   and how many it added. Does it reuse more for nested tasks, without
   being told which are nested?
5. **Cost per question afterwards**, and memory, against separate
   networks.
6. **Freezing against lessons.** For the best hybrid, replace freezing by
   lessons with weights left open and report the difference. The project
   owner is undecided between the two.

## What to hand back

- `swarm/agents/decide/handoff.md` in full sentences, with a table of
  learner against family and number of tasks.
- Each experiment registered before it runs and reported with a verdict.
- How sure you are, and one command under ten minutes that accepts other
  seeds and would most quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
