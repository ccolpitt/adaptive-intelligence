# Brief, round eight: `scaling`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND8.md`,
then findings L4 and L6 in `wiki/Findings.md`,
`swarm/agents/unrelated/handoff.md`, `swarm/agents/unrelated/notes.md` and
`swarm/agents/ladder16/handoff.md`.
**Your name on the board:** `scaling`. **Your folders:**
`growing_networks/work/scaling/` and `swarm/agents/scaling/`. You may import
code from `growing_networks/work/unrelated/`, `ladder16/` and `chooser/`;
do not change files there.
**Your processor core:** logical core 1 only. **Time:** 150 minutes.

## Background

With weights left open and lessons on old tasks, one network taught
different operations on the same two numbers cost 2.3 times separate
networks at 2 tasks, 4.7 at 4, 13 at 8 and 49 at 16. The separate bill
grows in step with the number of tasks; the shared bill grows much faster.
Nobody has yet taken that bill apart. The project owner prefers weights
left open to freezing, if it can be made to work, so it matters whether
this growth is a law or a fault of the present recipe.

The present recipe: at each step train the new task plus the two old tasks
doing worst; test every old task every 10 steps on all its questions; a
one-hot task selector; tanh neurons; one fixed size for the whole run.

## The question

> **With weights left open, why does the cost of keeping old tasks right
> grow faster than the number of tasks, and is there a recipe under which
> the cost of adding one more task stays flat?**

## What to do, in order

Work on the "different operations on the same numbers" family at 4, 8 and
16 tasks (and 32 if it fits), with the `unrelated` code as the starting
point.

1. **Take the bill apart.** For each stage: compute spent on the new task,
   on lessons, and on tests; how many times an old task slipped and had to
   be repaired; how many steps the new task needed against alone. Which
   term grows fastest?
2. **Cheaper tests.** Test old tasks on a sample of questions; test less
   often; test only the tasks most likely to have slipped. Report the bill
   and whether any task ended wrong.
3. **Cheaper lessons.** Lessons only on tasks a test shows have slipped
   (round seven's ladder used this); lessons on a sample of an old task's
   questions; lessons on only the questions it now gets wrong.
4. **Less damage in the first place.** A smaller learning rate for
   weights that old tasks rely on (by attribution or by which neurons
   fire); a penalty for moving those weights; a larger network; ReLU
   neurons so that each task uses part of the network. Report how often
   old tasks slip under each.
5. **The curve.** For the best recipe, cost of adding task number n against
   n, up to as many tasks as fit, with the separate cost beside it. Say
   plainly whether it is flat, rising slowly, or still rising fast.
6. **Does the recipe carry over?** Run the best recipe on the four
   different skills, and on the whole task ladder (where the figure to
   beat is 0.85).

## What to hand back

- `swarm/agents/scaling/handoff.md` in full sentences, with the bill taken
  apart and the curve.
- Each experiment registered before it runs and reported with a verdict.
- How sure you are, and one command under ten minutes that accepts other
  seeds and would most quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
