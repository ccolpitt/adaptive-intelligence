# Brief, round nine: `gatedreuse`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND9.md`,
then findings M5, M6 and L5 in `wiki/Findings.md`,
`swarm/agents/decide/handoff.md`, `swarm/agents/binding/handoff.md` and
`swarm/agents/router/handoff.md`.
**Your name on the board:** `gatedreuse`. **Your folders:**
`growing_networks/work/gatedreuse/` and `swarm/agents/gatedreuse/`. You may
import code from `growing_networks/work/decide/`, `unrelated/` and
`router/`; do not change or write files there.
**Your processor core:** logical core 0 only. **Time:** 150 minutes.

## Background

A new task can be put on a network that already holds old tasks in several
ways. Round eight measured three. Fresh neurons, with old ones frozen and
not read, cost about the same as a separate network whatever the task.
Reading the frozen answers of old tasks cost 0.18 times a separate network
on a chain where each task builds on the last, and 1.2 to 3 times on
unrelated tasks. A rule that tried each option briefly could not tell
which kind of task it faced, and its trials were costly.

In the same round a different agent found that a **hard gate** (a
multiplier that is exactly 0 or 1) with a cost on open gates learned by
itself which of its inputs to ignore. Nobody has pointed that at reuse.

## The question

> **If a new task reads the frozen neurons of old tasks through hard gates
> that cost something to keep open, does it end up reading old neurons
> where they help and closing them where they do not, at a cost at or
> below separate networks on nested, unrelated and mixed tasks?**

## What to do, in order

Use `decide`'s families (different operations; the eight-task chain;
nested bracket tasks; the mixed sequence), its count of compute, and give
the separate networks every trick your learner gets, as `swarm/ROUND9.md`
requires. That includes the warm-up `decide` found.

1. **The gated reader.** A new task gets a few fresh neurons and may read
   every old neuron (hidden neurons and answer neurons, as two arms)
   through a hard gate per old neuron. Gates start open or closed (try
   both), and each open gate adds to the loss. Old neurons are frozen.
   A closed gate costs nothing at answer time.
2. **Does it choose?** For each family at 4 and 8 tasks: how many gates
   end open for each new task. The hope: many on the chain and the
   bracket tasks, few on different operations, with nobody telling it
   which is which.
3. **The ratio**, ten seeds not used for tuning, at 2, 4, 8 and 16 tasks
   where the family allows. Count the cost of having the gates open during
   training.
4. **Against the three fixed ways** of round eight on the same seeds, and
   against the best of the three chosen with hindsight for each family.
   How close does the gated reader come to that?
5. **The cost of opening.** The cost per open gate is a number you choose.
   Report results over a range of it, and say whether one value works for
   every family.
6. **Hidden neurons against answers.** Round eight read only old answer
   neurons. Does reading old hidden neurons make the bracket tasks pay
   (`decide` found reading B1's answers gave B2 nothing)?

## What to hand back

- `swarm/agents/gatedreuse/handoff.md` in full sentences, with a table of
  method against family and number of tasks, and of gates left open.
- Each experiment registered before it runs and reported with a verdict.
- How sure you are, and one command under ten minutes that accepts other
  seeds and would most quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
