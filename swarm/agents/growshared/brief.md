# Brief, round ten: `growshared`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND10.md`,
then findings K1, L4, M4, M6, M2 and N4 in `wiki/Findings.md`,
`swarm/agents/copyadapt/handoff.md`, `swarm/agents/decide/handoff.md`,
`swarm/agents/deepladder/handoff.md` and `swarm/agents/squeeze/handoff.md`.
**Your name on the board:** `growshared`. **Your folders:**
`growing_networks/work/growshared/` and `swarm/agents/growshared/`. You
may import code from `growing_networks/work/copyadapt/`, `decide/`,
`deepladder/`, `ladder16/` and `unrelated/`; do not change or write files
there (check that imported code does not write caches into those folders).
**Your processor core:** logical core 0 only. **Time:** 150 minutes.

## Background

The project owner holds as a conviction that several skills sharing one
set of neurons will be learned faster and with fewer neurons than if each
had its own network, and has asked us to keep pressing until one shared
network is the cheaper way.

Here is where that stands. One network is taught tasks one after another,
with its weights left open (any weight may change while a new task is
learned) and with practice on old tasks when a test shows one has been
damaged. On the four bracket tasks, where each task contains the one
before, a later task then needs a fifth to a third of the training steps
it needs alone: the third bracket task takes 70 to 80 steps on the shared
network against about 500 in a network of its own. That saving in steps
has held in every experiment.

The saving in compute (multiplications and additions actually done) has
not. The shared network has a fixed, large size from the start (44 to 80
hidden neurons), so each of its steps costs much more. Meanwhile we
learned to train a single task more cheaply: start its network small, add
neurons only when learning stalls, and begin with a short warm-up on a few
questions. Separate networks trained that way cost about half as much as
fixed-size ones, and against them the shared network costs 2.0 to 2.55
times as much (finding N4). Nobody has given the shared network the same
treatment.

## The question

> **If the shared network starts small and grows only as the tasks need,
> with a warm-up, does it learn the four bracket tasks, and then the whole
> 16-task ladder, for less compute than separate networks that are grown
> the same way, with every task still learned?**

## What to do, in order

1. **Both sides in one code base, counted the same way.** Reproduce, on
   the four bracket tasks: separate networks grown from small with a
   warm-up; and the fixed-size shared network with weights left open.
   Confirm roughly 1 against 2.0 to 2.55, and the steps for each task.
2. **Grow the shared network.** It starts with the size the first task
   needs. When a new task stalls, add neurons (try adding a few at a time
   and one at a time). Weights stay open; old tasks get practice only when
   a test shows damage; a warm-up on a few questions starts each task.
   Report steps and compute per task, total compute against the grown
   separate networks, final size, and whether every task is learned. Ten
   runs from random starts not used for tuning.
3. **Where does the remaining cost come from?** Split the shared bill
   into: training the new task, practice on old tasks, tests, and the cost
   of the network being larger than the task alone would need. Attack the
   largest part first. Ideas already measured elsewhere: practice only on
   damaged tasks; fewer tests; lower learning rate on weights old tasks
   rely on; freezing the neurons of tasks that are unrelated while leaving
   open those of the task being built on.
4. **Do not pay for neurons a task does not use.** With neurons that can
   be switched off per task by a hard gate (a switch that is exactly on
   or off), a question should only run the neurons its task needs. Does
   that remove the "larger network" part of the bill for the small tasks?
5. **The whole task ladder**, once the four bracket tasks are below 1 or
   you have run out of ideas for them. Report against grown separate
   networks and against the fixed-size ones of round eight.
6. **Say plainly where it stands.** A table: for each version you tried,
   steps saved, compute ratio, tasks learned. If the ratio is still above
   1, name what is in the way and the next thing to try.

## What to hand back

- `swarm/agents/growshared/handoff.md` written for a reader who was not
  there (see `swarm/ROUND10.md`), with the table of versions.
- Each experiment registered before it runs and reported with a verdict.
- How sure you are, and one command under ten minutes that accepts other
  random starts, does not overwrite registered result files, and would
  most quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
