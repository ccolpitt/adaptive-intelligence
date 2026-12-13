# Brief, round six: `games`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND6.md`,
then `wiki/Connect Four.md` (rewritten on 13 Dec; read all of it),
`swarm/agents/games/handoff-round5.md`, and findings J3 and J8 in
`wiki/Findings.md`.
**Your name on the board:** `games`. **Your folders:** the working copy
`.worktrees/games` (branch `swarm/games`; commit there, never push, never
commit weight files) and `swarm/agents/games/`. An earlier agent with your
name worked here; build on its files, do not overwrite results.
**Your processor cores:** logical cores 5, 6, 7, 13, 14 and 15 only. These
are three real cores, each seen twice. **Time:** 150 minutes.

## Background

The project owner asked for three things about Connect Four training.

1. **Standard curves.** "It'd be helpful to see a plot of increase in
   performance, number of states explored, fraction of dead or blown-up
   nodes, win rate vs. random. Track these numbers as vectors, and then
   call a python script or notebook to compare different design decisions
   on these standard metrics. X-axis should be game episodes."
2. **Different designs.** "Could we try a couple different architectures,
   like number of convolutional layers, or learning rate, or something
   else, and see whether the performance is different?"
3. **Random moves for the whole game.** In self-play the move is drawn at
   random, in proportion to the search's attention, for the first 12 moves
   only (`sampling_moves = 12` in `harness/agents/policy_value.py`); after
   that the most-examined move is played. Noise is mixed into the search at
   every move. The cut-off at 12 was never tested. The owner asked to try
   drawing at random all the way through.

The owner's purpose: "the only point on doing these c4 experiments is so we
can gain intuition or taste on where to direct future experiments lower
down." So the output that matters is a clear picture of what moves the
curve and what does not.

Facts to build on. A network of 81,885 weights (`head_kind="conv1x1"`)
plays as well as the champion's 764,872. The champion fires sparsely: 12.6%
of units per position, and 17 of 64 first-layer detectors are dead. Training
from random weights gains most in its first 16,000 games and is flat after
about 32,000. Your round-five runs used a search of 50 positions and
reached about 0.42 on the solver ladder at 4,000 games. The long run named
`head` was paused to give you these cores.

## The question

> **Which design choices change how fast Connect Four is learned per game
> played, shown on one set of standard curves?**

## What to do, in order

1. **The curves, first.** Make every training run write, each cycle, one
   row with: games played; score on the solver ladder; the finer yardstick
   you built (win rate against solvers looking one and two moves ahead);
   win rate against a random player; number of distinct positions seen in
   self-play so far; share of ReLU units that never fired on a fixed sample
   of positions (dead); share of units whose output is very large on that
   sample (say what "very large" is); the move loss and the value loss; and
   seconds of processor time. Write a script,
   `experiments/compare_runs.py`, that takes any set of runs and draws each
   measure against games played, one line per run, into one picture file,
   and prints a table at set numbers of games. Test it on your round-five
   runs if their logs allow.
2. **Time one cycle** of each design on one core before choosing how far
   to run. Choose a length that lets every arm finish inside your time, and
   say what it is. A search of 50 positions is acceptable.
3. **The baseline, twice**, with different seeds, so that the spread
   between two runs of the same design is known. No difference between
   designs smaller than that spread may be reported as real.
4. **The arms**, each changing one thing from the baseline (the
   81,885-weight network, learning rate 0.001, three convolution layers of
   64 detectors, random draws for 12 moves):
   - random draws for the whole game (`sampling_moves` of 42);
   - random draws for 4 moves;
   - two convolution layers; five convolution layers;
   - 32 detectors per layer; 16 detectors per layer;
   - learning rate 0.0003; learning rate 0.003.
   Run as many as fit, in that order of priority. One run each is
   acceptable where the baseline spread is reported.
5. **Report**: the picture, the table, and for each arm one sentence saying
   whether it is ahead of, level with, or behind the baseline by more than
   the spread, and at how many games.
6. **What it suggests for the small networks.** One short paragraph: which
   of these results should change how the growing-networks agents work.

## What to hand back

- A handoff at `swarm/agents/games/handoff-round6.md` in full sentences.
  Put the picture at `swarm/agents/games/out/round6_curves.png` (a picture
  file is fine in git; weight files are not).
- Each experiment registered before it runs, with a prediction, and
  reported with a verdict.
- Run the full tests (`python -m pytest -q` in the working copy) after your
  edits and report the count.
- How sure you are, and one command under ten minutes that would most
  quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
