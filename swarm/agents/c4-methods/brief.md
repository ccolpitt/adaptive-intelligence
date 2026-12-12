# Brief, round three: `c4-methods` (Connect Four, which learning method)

**Read `swarm/README.md`, then `swarm/ROUND3.md`, then `swarm/STATUS.md`.**
Your name on the board is `c4-methods`.
**Your working copy:** `/local/home/cmcol/projects/adaptive-intelligence/.worktrees/c4-methods`
(branch `swarm/c4-methods`, from `swarm/connect-four`).
**Your processor cores:** logical 3, 4, 11, 12 (two real cores).
**Experiment ids you may use:** `exp-040` to `exp-049`.
**Time:** 150 minutes. Runs may outlast you; make them detached and resumable.

## The question

The person asked us to lean into reinforcement-learning methods: PPO, A2C,
double DQN, reward shaping, whatever it takes to master Connect Four from
nothing. So far this project has used two families:

- value learning with one set of outputs (DQN-style), four lines of policies,
  best score 0.113;
- two outputs trained on what a search concluded (the AlphaZero recipe),
  best score 0.705, about ten minutes of one core per 200 games.

> **Per hour of this machine, starting from nothing, which method gets the
> highest score on the fixed yardstick? And can a cheap method give an
> expensive one a head start?**

## What to do

1. **You already have the baseline curve.** Three seeds of the plain
   two-output recipe ran 18 cycles (3,600 games, about 4.5 core-hours each)
   and reached 0.348, 0.402, 0.384. The per-cycle scores are in
   `swarm/agents/openings/runs/control-s10*/` and
   `swarm/agents/openings/final-analysis.txt`. Do not rerun it.
2. **Build the policy-gradient family: PPO, and A2C as its simpler
   relative.** No search, so each game is far cheaper and many more games fit
   in an hour. Train by self-play against a pool of the policy's own earlier
   versions (playing only the latest version tends to go round in circles).
   Keep it self-contained in `experiments/`, using the existing game and the
   existing evaluator, so that its policies are scored by exactly the same
   yardstick. Use the same network body as the two-output recipe unless you
   have a measured reason not to.
3. **Run the comparison at equal core-hours.** At least two seeds per method,
   more if they fit. Register it first, with a prediction for each method.
   Measured at 1, 2 and 4 core-hours: the score with no search on the
   standard ladder (the score of record), the score on the fresh openings
   (the version 2 yardstick is in your branch), and the rates of taking an
   available win and blocking a forced loss.
4. **Reward shaping, as its own arm.** One shaping at a time, added to the
   best policy-gradient setup: for example a small reward for making three in
   a row with the fourth cell open, or a small penalty per move to encourage
   finishing. Earlier work here found shaping helped only from a cold start
   and that a quota of end-of-game positions did harm (`exp-007`, `exp-011`
   to `exp-015` in `python -m harness story`). Read those first.
5. **The head start.** Take the best cheap policy and continue it with the
   search-trained recipe. Does it reach a given score in fewer core-hours
   than the search-trained recipe from nothing? This is the result most
   likely to change what `c4-zero` does next, so tell it on the board.
6. Double DQN: the earlier lines already cover it. Rerun it only if it is
   nearly free and you think the old result was held back by a defect since
   fixed. Otherwise cite the record.

## A fair warning

Published results say that search-trained self-play is what masters board
games, and that policy-gradient methods alone usually level off lower. That
is a prior, not a result on this machine. Report what you measure. A method
that loses clearly is a useful finding, recorded with the same care.

## Limits

Never edit an existing evaluation definition, the reference players or the
promotion gate. The score of record is the policy with no search. Do not
push. Do not touch other agents' working copies.

## What you hand back

`swarm/agents/c4-methods/handoff.md`: one table of method against score at
equal core-hours, with seeds; what is still running and how to resume it;
which method you would back for the long run and why; and every idea you did
not get to, in the idea log.
