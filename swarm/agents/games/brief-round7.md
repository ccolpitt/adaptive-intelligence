# Brief, round seven: `games`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND7.md`
(in the main folder), then finding K7 in `wiki/Findings.md`,
`swarm/agents/games/handoff-round6.md` and `swarm/agents/games/notes.md`.
**Your name on the board:** `games`. **Your folders:** the working copy
`.worktrees/games` (branch `swarm/games`; commit there, never push, never
commit weight files) and `swarm/agents/games/`. Earlier agents with your
name worked here; build on their files, do not overwrite results.
**Your processor cores:** logical cores 5, 6, 7, 13, 14 and 15 only (three
real cores, each seen twice). **Time:** 150 minutes.

## Background

Round six trained a small Connect Four network from random weights to
3,000 games, four times with the same design and once with each of eight
changes. Four runs of the same design scored 0.077 to 0.219 on the solver
ladder, and every changed design fell inside that range. So nothing could
be concluded, except that single runs are worthless at this length. The
one arm that stood out was drawing the move at random for the first 4
moves only (0.250, against a baseline mean of 0.131). Drawing at random
for the whole game, which the project owner asked about, scored 0.109 and
saw fewer distinct positions.

The standard curves and the comparison script exist
(`experiments/c4_curves.py`, `experiments/compare_runs.py`). All run
folders from round six are in `swarm/agents/games/runs/r6`.

## The question

> **With four runs per design, does drawing the move at random for 4 moves
> learn faster than for 12 or for 42, and is there a yardstick on which two
> runs of the same design agree more closely?**

## What to do, in order

1. **A yardstick with less noise, first, from the runs you already have.**
   For the four baseline runs, compute the spread between runs on each
   measure you recorded (solver ladder, win rate against the solvers
   looking one and two moves ahead, both losses) and on new ones that cost
   no training: for example the share of decisive positions kept, on a
   fixed set of solved positions; or agreement with the champion's move on
   a fixed set of positions. Report, for each, the gap between the best
   and worst baseline run divided by the gain from 1,000 to 3,000 games.
   Pick the measure where that is smallest and say so.
2. **Three designs, four runs each**: random draw for 4, 12 and 42 moves.
   The 12-move runs exist (seeds 1 to 4). Seed 1 exists for 4 and 42. Run
   seeds 2, 3 and 4 for each: six new runs to 3,000 games, at about 45
   minutes of processor time each. Start these early.
3. **Report** each design's four runs on the old and the new yardstick,
   with the median and range, and say plainly whether any design is outside
   the spread of the others. Update the picture.
4. **If processor time remains**, extend the baseline runs and the best
   design to 6,000 games, since round six found the spread only opens
   after about 2,000 games.
5. **One paragraph for the growing-networks agents:** what this says about
   how many runs and what kind of yardstick a comparison needs.

## What to hand back

- `swarm/agents/games/handoff-round7.md` in full sentences; the picture at
  `swarm/agents/games/out/round7_curves.png`.
- Each experiment registered before it runs and reported with a verdict.
- The full test count from `python -m pytest -q` in the working copy, and
  a commit of your code there.
- How sure you are, and one command under ten minutes that would most
  quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in one or two sentences, before any detail.
