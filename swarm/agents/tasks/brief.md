# Brief: `tasks` (Stream B, growing networks)

**Read `swarm/README.md` first.** Your name on the board is `tasks`.
**Your folder:** `growing_networks/work/tasks/`.
**Your processor core:** 12 (`taskset -c 12`, thread variables set to 1).
**Time:** 150 minutes from when you start.

## Why this work matters

The person leading this project called this the crux: *how do we even pose
these simple problems, so that we do not impose a design?* A network sees only
numbers on input nodes. Someone decides how "true", "4" or "2.5" becomes
numbers. Every choice builds in an assumption, and people seem to hold whole
numbers, fractions and yes-or-no facts in different, efficient ways. We want
to measure what each choice costs, and to let the network find its own way
where it can. Your second job is the yardstick: without knowing the smallest
network that *can* solve a task, nobody can say whether a growth rule wasted
nodes.

## What to do

1. **The yardstick: the smallest network for every small task.** For all 16
   true-or-false functions of two inputs and all 256 of three inputs, find the
   fewest hidden nodes and the fewest connections with which a network of the
   core kind (`growing_networks/core/network.py`) can answer every question
   correctly. Say for each whether the number is proven or only the best
   found. Start with what is known: a function that a single line can split
   needs no hidden node (14 of the 16 two-input functions; check the count for
   three inputs yourself). Write the table to
   `growing_networks/work/tasks/smallest_networks.json` and post it; `growth`
   and `search` are waiting for it. Do this first.
2. **Does the way a task is shown change how hard it is?** Take the same
   tasks under at least three representations: true as +1 and false as -1;
   true as 1 and false as 0; and one input node per value ("this line is on
   when the value is true, that line when it is false"). Measure examples
   needed for mastery, and the size of network needed, with a control and at
   least ten seeds. Register it first.
3. **"Same" beyond true and false: 1 = 1, 4 = 4.** Define the task "are these
   two small whole numbers equal?" for numbers 0 to 7, and compare at least
   three ways of showing a number: one node carrying the size of the number;
   one node per possible number; the number's binary digits. Measure the same
   things. Which one lets a network that has learned 0 to 5 get 6 and 7 right
   without being taught them? That last measurement is the important one: it
   tells us which representation carries the *idea* of equality and which
   only memorises cases.
4. **Let the network choose.** Try the least-imposed version you can build:
   give each value an arbitrary learned code (a few numbers per value,
   adjusted by the same error signal as the rest) and see what codes the
   network settles on for equality and for "adding one". Do the learned codes
   for numbers come out in order? Report what you see even if it is a mess.
5. **Propose ladder version 1** in `growing_networks/work/tasks/ladder.md`:
   each rung defined exactly (every question and answer), the next rungs after
   true-or-false (adding one, addition, subtraction, multiplication,
   comparison; expressions with brackets where the *operator is part of the
   question*, so the network must act as a small calculator), which functions
   are held back for testing rules, and how fractions might be shown. Say what
   "least imposed design" means in a way that can be measured.

## Standards

- `growing_networks/core/tasks.py` and `evaluator.py` are protected. Define
  new tasks in your own folder with the same `Task` class and new names.
  Scoring must stay exact: every question listed, mastery means all right.
- Use published work for ideas and for results to reproduce (small arithmetic
  tasks whose learned internal codes have been studied in detail; counts of
  functions a single line can split; minimal networks for parity). Record what
  you read in `reading.md`, and say for each source whether you checked it or
  are going from memory.
- Every measurement is a registered experiment with a checkable prediction.

## What you hand back

`handoff.md`, the yardstick table, the representation results, the proposed
ladder, and a plain answer to: *which way of posing a problem imposed the
least and cost the least, on the evidence so far?*
