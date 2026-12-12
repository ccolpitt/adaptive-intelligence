# Brief, round four: `open-weights`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md`, `swarm/ROUND4.md`,
then `wiki/How a network is taught here.md`, `wiki/Theory notes.md` (notes
5 and 6), `wiki/Formal definitions.md`, and the round-three handoffs of
`growth` and `language` (`swarm/agents/<name>/handoff-round3.md`).
**Your name on the board:** `open-weights`. **Your folders:**
`growing_networks/work/open_weights/` and `swarm/agents/open-weights/`.
**Your processor core:** logical core 0 only. **Time:** 150 minutes.

## Background

When one network learns tasks one after another, training on a new task can
damage an old one. So far the reliable cure has been **freezing**: once a
task is learned, the hidden nodes it depends on are fixed for ever, and new
tasks may read them but not change them.

The person is not convinced. Their view: freezing is a legitimate option,
but it means the network can only ever grow, and it stops an old way of
doing something from being improved by a new one. A person who memorised
the multiplication table still gets better at multiplying by learning to
reason about it; freezing the memorised version would prevent that. **The
person's hypothesis is that keeping weights open, and reviewing old tasks,
will win on accuracy and on work. They want the evidence to decide.**

What is known from earlier rounds (old work measure, random tasks):
- Thirty-two tasks: 9 hidden nodes when all are taught together, 15 to 19
  when taught one after another with freezing, 66 when each task has its
  own nodes (`gr023`).
- Going back only to a task that has slipped matched practising everything,
  at a fifth of the work, on six tasks (`l016`).
- Freezing lowered that schedule's result, because frozen nodes cannot be
  reshaped (`l016`).

Nobody has yet run open weights with review against freezing at 16 and 32
tasks, with the corrected loss and the new work measure.

## What to do, in order

1. **The main comparison.** Teach 8, 16 and 32 tasks one after another on
   one network. Use related tasks as well as random ones (for example a
   family of three-input logic tasks in which later tasks are built from
   earlier ones), because random tasks understate what open weights can
   share. Arms, with everything else equal:
   - **Freeze** what each learned task depends on (the incumbent).
   - **Open, review when slipped**: nothing frozen; every few steps test the
     old tasks and go back to any that has slipped.
   - **Open, mixed lessons**: nothing frozen; each step trains the new task
     and a rotating few of the old ones, the way a school timetable brings
     the same subjects round every day.
   - **Open, periodic joint re-teaching**: nothing frozen; after every k
     new tasks, teach all tasks so far together for a while, then remove
     nodes nothing needs. Try two or three values of k.
   - **Together from the start** (the mark to beat; not available in real
     life because tasks arrive over time).
   Report, for each: tasks still learned at the end (the target is all of
   them); hidden nodes; compute; memory; the combined work figure.
2. **Find the best timetable.** Within "open, mixed lessons", how many old
   tasks per step, chosen how (round-robin, least recently seen, lowest
   accuracy)? Within "review when slipped", how often to test, now that
   tests cost compute?
3. **Does an old task get better?** The person's multiplication example.
   Pick a task that can be done two ways (through a node built for it, or
   through nodes built later for related tasks). With open weights, does
   the old task come to use the newer nodes, and does the network shrink?
   With freezing it cannot. Measure it with the ablation effect.
4. **What happens at a fixed size.** Cap the hidden nodes at the number the
   "together" arm needed. Which arm still learns everything?
5. **If time remains:** the same comparison with hidden nodes allowed to
   read hidden nodes.

## What would refute the person's hypothesis

Say so plainly if you see it: at 16 and 32 tasks, every open-weights arm
either loses tasks that freezing keeps, or costs more work for the same
tasks.

## What you hand back

`swarm/agents/open-weights/handoff.md`, written so the person can read it.
Lead with one table (arms down the side; tasks kept, hidden nodes, compute,
memory, work across the top) and a plain verdict on open weights against
freezing.
