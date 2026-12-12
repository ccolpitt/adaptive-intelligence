# Brief: `openings` (Stream A, Connect Four)

**Read `swarm/README.md` first.** Your name on the board is `openings`.
**Your working copy:** `/local/home/cmcol/projects/adaptive-intelligence/.worktrees/openings`
(branch `swarm/openings`). Work and commit only there. Post to the board in
the main repository path.
**Your processor cores:** 5 to 10, six cores. One training run per core
(`taskset -c 5`, `taskset -c 6`, and so on, thread variables set to 1).
**Time:** 150 minutes from when you start. Your runs will outlast you. That is
intended: the next agent collects them.

## Why this work matters

The strongest diagnosis this project has produced is item 0 of
`docs/hypothesis-queue.md`: the policy plays well in positions that its own
self-play produces and badly in positions it never visits. The benchmark's
opponents are solvers, whose positions look nothing like self-play. That alone
could explain a score of 0.70 and not 0.90. The cheapest remedy, which borrows
no knowledge of what a good move is: **start each self-play game with a few
random moves**, so training sees varied positions.

## The experiment

One change, tested from scratch against a plain control.

- **Control:** the current two-output recipe (see
  `experiments/exp_028_two_heads.py`), unchanged.
- **Treatment:** the same, except that the first few moves of every self-play
  game are chosen at random, and those random moves are not used as training
  targets. You choose how many and justify the choice in the registration
  (a random number from 0 to 6 per game is a reasonable start; borrow from
  published self-play work if it gives a better-founded value).
- **Seeds:** three per arm, six runs, one per core, all at once.
- **Budget:** every run gets the same number of cycles of 200 games. Time one
  cycle on one core first. Then choose the largest number of cycles that all
  six runs finish in about 3.5 hours of wall-clock time, and state it. For
  scale: the original run reached 0.20 by cycle 8, 0.32 by cycle 12 and 0.39
  by cycle 20, so even a short budget separates a real effect.
- **Measured at the budget:** the ladder score with no search (the score of
  record); the rates of taking an available win and blocking a forced loss,
  both on positions from the policy's own play and on positions from random
  play (`python -m harness tactics-by-geometry`).
- **Prediction, written before the run:** state by how much you expect the
  treatment to beat the control on the off-distribution tactical rates and on
  the ladder score, and what result would refute the diagnosis. The spread
  between seeds on this project is about 0.06 ladder points; a difference
  smaller than that with three seeds is inconclusive, and you say so.

## Things that will bite if you skip them

1. **Six runs must not write to the same store.** The store is append-only
   files with no locking, and policy ids may be allocated by counting. Check
   how ids are allocated before launching. The safe design is a separate store
   directory per run. Prove to yourself that two runs cannot collide, and say
   how in your notes.
2. **The change must be one switch that is off by default.** Add it as a
   named setting in the training recipe, with a test showing that with the
   switch off the behaviour is exactly as before.
3. **Register before running** in the existing Connect Four registry
   (`docs/using-the-harness.md`, `docs/learning-rules.md` rule 10), and follow
   the existing experiment scripts as the pattern (`experiments/_common.py`).
4. **Make the runs resumable and detached.** Start each with `nohup` and
   `setsid`, write output to a log file, and write a one-line script
   `resume.sh` in your agent folder that restarts any run that is not alive.
   A run that dies must continue from its last finished cycle.
5. **Run the test suite before launching** (`python -m pytest`).
6. **Do not watch the runs.** Once they are going, post a `status` with where
   the logs are and when you expect them to finish, then sleep in long
   stretches. Use the waiting time to read the first cycles' records for
   anything that cannot be true (`docs/learning-rules.md`, rule 11).

## What you hand back

`handoff.md` with: the registration id, the six run directories and log files,
how to tell whether each is alive, the exact resume command, the cycle each
had reached when you stopped, any early numbers, and the analysis script the
next agent should run when the runs finish (write it now, while you know the
layout).
