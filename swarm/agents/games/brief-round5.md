# Brief, round five: `games`

**Read first** (all in the main folder
`/local/home/cmcol/projects/adaptive-intelligence`): `swarm/README.md`,
`swarm/ROUND3.md`, `swarm/ROUND4.md`, `swarm/ROUND5.md`, then
`swarm/agents/games/handoff.md` (round four), `wiki/Connect Four.md`, and
`swarm/agents/open-weights/handoff.md`.
**Your name on the board:** `games`.
**Your working copy:** `.worktrees/games`, branch `swarm/games`. An earlier
agent with your name worked here; build on it. Work and commit only there.
**Your processor cores:** logical 1, 2, 9 and 10 (two real cores).
**Experiment ids you may use:** `exp-062` to `exp-069`.
**Time:** 150 minutes. Runs may outlast you; make them detached and able to
resume.

## Background

Round four built one network in which every weight is shared between a
small game (three in a row on a 4 by 4 board, pieces fall) and Connect
Four. It found:

- Learning the small game first gave Connect Four an early head start (0.20
  on the yardstick in 600 to 1,200 games against 1,600 to 2,200), which was
  gone by 2,400 games, and cost about what it saved.
- Connect Four training wore the small game down, from about 0.93 of its
  positions played right to about 0.80.
- Training both games in turns held the small game at 0.833 without slowing
  Connect Four. That was one run.

In the same round, on small logic tasks, the agent `open-weights` found the
best cure for forgetting so far when a network cannot grow: **mixed
lessons**. Every step trains the new task together with the old tasks
currently doing worst, and old tasks are tested often. The person asked for
rules found on the small networks to be tried on games, and for the two
games to be interleaved so that one network plays both.

## The question

> **Can one network of fixed size learn Connect Four and keep the small game
> above 0.90, without slowing Connect Four? And does the early head start
> turn into a saving once forgetting is dealt with?**

## What to do, in order

1. **Three runs of the interleaving result**, registered first, since one
   run proves little: 50 small-game games per 200 Connect Four games,
   against Connect Four alone and against the small game alone at the same
   number of games.
2. **Mixed lessons for games.** Instead of a fixed share of small-game
   games, test the small game exactly every cycle or two (its exact score
   takes seconds) and spend small-game training only when the score has
   slipped, and on the positions it now gets wrong. The exact scorer tells
   you which those are. Compare with the fixed share in step 1: small-game
   score, Connect Four score, and total games.
3. **Does the head start become a saving?** With the best schedule from
   step 2, compare three runs that learn the small game first with three
   that start from random weights, counting *all* games played, small and
   large. Run to at least 4,000 Connect Four games if time allows, since
   round four stopped at 2,400.
4. **Tic-tac-toe as a first game**, before the falling-piece game: three
   games in a row on one network, all weights shared. Round four did not get
   to this. Report the score on each game at the end.
5. **A finer yardstick for early learning** (round four's idea `i125`). The
   168-game ladder cannot see differences below about 0.06. Add, as a new
   measure and without changing any existing one, the win rate against the
   solvers that look one and two moves ahead over several hundred games
   with random first moves. Use it in steps 1 to 3 beside the ladder.

## Limits

Never edit an existing evaluation definition, the reference players or the
promotion gate. The score of record is the policy with no search. Never
commit weights. Do not push. Do not touch the run `head`, which is still
training on cores 5 to 7. Round four used a search of 50 positions per move
to fit the time; say what you use.

## What you hand back

`swarm/agents/games/handoff-round5.md`. Lead with a plain answer to the
question in the box, one table, what is still running and how to check it,
and the command the coordinator should re-run.
