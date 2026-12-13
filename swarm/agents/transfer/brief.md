# Brief, round ten: `transfer`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND10.md`
(in the main folder), then findings B3, B8, J8, K7 and L7 in
`wiki/Findings.md`, `wiki/Connect Four.md`, and the handoffs in
`swarm/agents/bridge/` and `swarm/agents/games/` (rounds four to seven).
**Your name on the board:** `transfer`. **Your folders:** the working copy
`.worktrees/games` (branch `swarm/games`; commit there, never push, never
commit weight files) and `swarm/agents/transfer/`. Agents named `bridge`
and `games` worked in that working copy before you; build on their code
(`experiments/exp_052*`, `exp_060_carry_over.py`, `games_run.py`,
`games_three.py`, `c4_curves.py`, `compare_runs.py`), do not overwrite
their results, and number your experiments from exp-120. Put run folders
and weights under `swarm/agents/transfer/runs/` (not in git).
**Your processor cores:** logical cores 5, 6, 7, 13, 14 and 15 only (three
real cores, each seen twice). **Time:** 150 minutes.

## Background

The project's central hypothesis is that a network which has learned
related tasks learns the next one with less work. The project owner
holds this as a conviction and calls transfer between games "a key
milestone", and wrote: "we have to know whether we hit it or not, and what
the limitations of transfer learning are."

What we have so far is thin and points both ways.

- **Round three (finding B3).** A network that had learned tic-tac-toe
  reached a score of 0.95 on a related game with falling pieces in a
  median of 5,760 games, against 11,520 from nothing, on 3 of 3 paired
  runs. But the 60,000 games spent on tic-tac-toe were not counted, the
  learner was a simple one, and the step up to Connect Four could not be
  measured.
- **Round four (finding B8).** A network taught three-in-a-row on a 4 by
  4 board, then Connect Four, reached a score of 0.20 at Connect Four in
  600 to 1,200 games against 1,600 to 2,200 from nothing. The lead was
  gone by 2,400 games.
- **Round five (finding J8).** Counting the games spent on the small
  game, there was no saving.
- **Rounds six and seven (findings K7, L7).** Two runs of the same
  Connect Four design differ from each other by more than most effects we
  were trying to measure, so single runs tell us nothing.

So we do not know whether we have transfer between games. The reasons we
do not know are: too few runs, games too expensive to repeat, and no
agreed way of counting.

## The question

> **When a network has learned one game, does it learn a second, related
> game in fewer games played than a network starting from nothing, by
> more than the difference between two runs of the same kind? Does the
> gain last, does it survive counting the cost of the first game, and
> what does it depend on?**

## What to do, in order

Use games small enough that one run takes minutes, so that every arm can
have at least six runs from different random starts: tic-tac-toe;
three-in-a-row with falling pieces on 4 by 4 and 5 by 4 boards;
four-in-a-row on a 5 by 4 or 6 by 5 board. Use the network whose weights
do not depend on the board's size (`head_kind="fcn"`). Each of these
games can be solved exactly, so use exact scores (the share of positions
where the move keeps the best possible result) and not noisy match
scores.

1. **The yardstick and the spread first.** For each game alone, from
   nothing, six runs: games played to reach set exact scores (for example
   0.80, 0.90, 0.95), and the range between runs. No later difference
   smaller than that range may be reported as real.
2. **Pairs of games.** For several pairs (first game, then second game),
   six runs each: games played on the second game to reach each set
   score, against from nothing. Include: a pair that differs only in
   board size; a pair that differs in the rule (falling pieces or not);
   a pair that differs in how many in a row win; and the pair of the same
   game twice as the upper limit.
3. **The control that separates transfer from a head start.** The first
   "game" is the same game with the winner decided at random, so that the
   network is trained equally long and learns nothing true. If this helps
   as much as the real first game, what we are seeing is not transfer.
4. **Does the gain last?** Follow each run to a high score (0.95 or
   wherever the from-nothing runs level off), and report the gain at each
   set score. Round four's lead vanished.
5. **Counting everything.** Total games, first game included, to reach
   the set scores on the second game. Then on both games together, where
   the comparison is two separate networks. This is the one-network
   question for games.
6. **What carries over.** Carry over only the early layers, only the late
   layers, or everything; and with the carried layers frozen (locked) or
   left open to change. Which part holds the gain?
7. **Does the first game survive?** After the second game is learned,
   the exact score on the first, with and without occasional practice on
   it.
8. **If time remains**: three games in a row, easiest first. Is the third
   cheaper again?

## What to hand back

- `swarm/agents/transfer/handoff.md` written for a reader who was not
  there (see `swarm/ROUND10.md`). It must open with a plain statement:
  did we see transfer between games or not, how large, how long it lasts,
  whether it survives counting the first game, and what it depends on.
  Then the tables, each with the range between runs beside every figure.
- A picture of the learning curves at
  `swarm/agents/transfer/out/transfer_curves.png`: score against games
  played on the second game, one line per run, the arms in different
  colours.
- Each experiment registered before it runs and reported with a verdict.
- The full test count from `python -m pytest -q` in the working copy, and
  a commit of your code there.
- One command under ten minutes that would most quickly show you wrong.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in a few sentences, before any detail.
