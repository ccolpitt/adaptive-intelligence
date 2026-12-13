# 20261214 Brief, round eleven: `linelength`

**Read first:** `swarm/README.md`, `swarm/ROUND3.md` to `swarm/ROUND11.md`
(in the main folder), then findings O3, B8, J8 and B2 in
`wiki/Findings.md`, `swarm/agents/transfer/handoff.md` and its
`out/analysis.txt`, and `wiki/Connect Four.md`.
**Your name on the board:** `linelength`. **Your folders:** the working
copy `.worktrees/games` (branch `swarm/games`; commit there, never push,
never commit weight files) and `swarm/agents/linelength/`. The agent
`transfer` worked there before you; build on its code in
`growing_networks/work/transfer/` (inside the working copy), do not
overwrite its results, and number your experiments from exp-130. Put run
folders and weights under `swarm/agents/linelength/runs/` (not in git).
**Your processor cores:** logical cores 5 and 6 only. **Time:** 150
minutes.

## Background

The project's central conviction is that a network which has learned
related tasks learns the next one with less work. Round ten tested this
between small board games, with six runs per case and exact scores. The
exact score of a network on a game is the share of all positions in which
the move it chooses keeps the best result that perfect play allows; 1.0
is perfect.

The result was clear, and it had a clear limit (finding O3).

- When the second game has the same rule for winning as the first
  (three in a row), on a different board or with a different way of
  placing pieces, the network scores 0.92 to 0.97 on the second game
  before playing it, and reaches 0.95 in 320 to 640 games, against about
  5,900 games from nothing. A control shows this is not just a warmed-up
  network.
- When the rule for winning changes, from three in a row to four in a
  row on the same board, nothing carries over: 0.81 before playing, and
  no fewer games than from nothing.

That limit is the reason a small game gave Connect Four only a head
start that faded: a small game teaches three in a row and Connect Four
needs four. A person who knows three in a row grasps four in a row at
once, because the person holds the idea "a line of my pieces" apart from
its length. The network apparently learned "three" and "line" as one
thing.

## The question

> **Can a network be taught, or built, so that what it learns about three
> in a row carries over to four in a row: a clearly better score before
> playing, and clearly fewer games to learn it?**

## What to do, in order

Keep the method of finding O3: games small enough to solve exactly, exact
scores, six runs per arm from different random starts, the range between
runs beside every figure, and no difference inside that range reported as
real. Everything must meet the rule of no outside hands: the network may
be told which game it is playing only through its ordinary inputs.

1. **Reproduce the limit** on new random starts: three in a row on the 4
   by 4 board, then four in a row on the same board.
2. **Tell the network the length.** Give the network one extra input
   that says how many in a row win (3 or 4), on every position. Teach
   three in a row with that input set to 3; then switch to four in a row
   with it set to 4. By itself this cannot help, since the network has
   only ever seen 3. So also try teaching two lengths first (two in a row
   and three in a row, on the same board) and then asking for four.
   Report the score on four in a row before playing it, and games to
   reach 0.90, against from nothing and against the random-winner
   control.
3. **Make the line and its length separate inside the network.** The
   early layers look for small patterns of pieces. Try a network whose
   pattern detectors are applied again to their own output, so that a
   line of four can be found as "a line of three with one more", and one
   where the same detector is run along a row with a count kept of how
   many in a row it has seen. Say exactly what each is, as ordinary
   PyTorch layers.
4. **A game that needs both.** Teach a game where the number in a row
   needed to win is different from game to game and is given as the
   input of step 2. Does the network then play a length it has never
   been asked for?
5. **Up one size.** If something works, try it once on the step that
   matters: a three-in-a-row game on a 5 by 4 or 6 by 5 board, then four
   in a row on a board large enough to be interesting. If the larger game
   cannot be solved exactly, use games against a perfect player looking
   a fixed number of moves ahead, with at least six runs.
6. **Say plainly** which change, if any, made the length carry over, how
   much, and what was designed by you and what the network found.

## What to hand back

- `swarm/agents/linelength/handoff.md`, dated in its title, written for a
  reader who was not there. Sections: the plain answer; each thing tried
  and what happened, as a table with the range between runs; a picture of
  the learning curves at `swarm/agents/linelength/out/curves.png`; the
  rule of no outside hands; how sure you are; the command that would
  show you wrong.
- Each experiment registered before it runs and reported with a verdict.
- The count of passing tests from `python -m pytest -q` in the working
  copy, and a commit of your code there.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
