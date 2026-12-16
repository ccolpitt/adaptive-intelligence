# 20261216 Brief, round twelve: `games`

**Read first:** `swarm/ROUND12.md` and everything it tells you to read.
Then `wiki/Connect Four.md`, findings G1, G2, O3 and P7 in
`wiki/Findings.md`, `swarm/agents/transfer/handoff.md` and
`swarm/agents/linelength/handoff.md`.
**Your name on the board:** `games`. **Where you work:** the working copy
`.worktrees/games` (branch `swarm/games`), in a new folder
`growing_networks/work/gamesmix/` there, with run files in
`swarm/agents/games/runs12/` and your notes and handoff in
`swarm/agents/games/` of the main repository. You may import the code of
`growing_networks/work/transfer/` and `linelength/`; do not change it.
You may commit on `swarm/games`. Do not push. Run `python -m pytest -q`
before your last commit. Number your experiments from `exp-140`.
**Your processor cores:** logical cores 6 and 7 only. **Seeds:** 12600 to
12699. **Time:** 150 minutes.

## Background

The project owner made three decisions about games on 15 December 2026.

1. **What "mastered" means for Connect Four.** "If the connect four agent
   can one-shot beat an agent that perfectly thinks ahead 6 or 8 moves
   ahead, we can call it 'mastered'." One-shot means the network chooses
   its move with no thinking ahead. The champion is
   `connect4-L5-pol-00190`. On the standard yardstick it scores 0.705 with
   no thinking, and a perfect-play program looking 8 moves ahead scores
   0.717 on the same yardstick, but the two have never been played
   against each other. `python -m harness play-solver --depth 8` plays
   the perfect-play program.
2. **Do not give up on three in a row helping four in a row.** "We have
   to find situations where simple tasks reduce the number of questions
   to master a more complex task." Round eleven found that three in a row
   does not carry over to four, and that four helps three (finding P7).
   The two-arm test and the qualities of learning (durability, relearning
   saving, forward help, head start) are defined in section 2a of
   `wiki/Formal definitions.md`.
3. **Several games at once.** "See whether we can master connect 4 plus
   checkers plus tic tac toe faster if we combine into a single
   environment and let the agent choose how to interleave tasks. See if
   the same pattern holds as with logic tests." On the logic tasks, a
   learner that chose its own next task used about 0.7 times the work of
   a fixed order (findings K3 and P2).

## The question

> **Is Connect Four mastered by the owner's definition, and in small
> games does teaching a simpler related thing first, or letting the
> learner choose among several games, reduce the games needed and make
> the learning more durable?**

## What to do, in order

1. **The mastery test (first, under 25 minutes).** The champion with no
   thinking ahead against the perfect-play program looking 6 moves ahead,
   and then 8, from the 14 standard openings and the 120 fresh openings,
   each side once. Report wins, draws and losses, and the share of points
   (a win 1, a draw one half). "Beats" means more than half the points.
   Repeat with the champion thinking (200 positions for each move), for
   comparison only.
2. **The two-arm test on four in a row, with simpler things that are part
   of it.** Round eleven taught a different game first. Now teach true
   parts of the same game first, as exact tasks with solved answers:
   "is there a line of four on this board?", "which move makes four?",
   "which move stops the other player making four?". Arm A: four in a row
   on the 4 by 4 board from nothing. Arm B: those tasks first, then the
   game. Arm C: a control of equal length with coin-flip answers, in a
   network that is thrown away (label it as a control). Six random
   starts. Report games to an exact score of 0.90, the head start, and
   durability: after the network then learns a second game with no
   practice of the first, how much of the first is left, and how many
   games bring it back.
3. **Several games in one environment.** One network (the one of finding
   O3, which plays any board size) and these games: tic-tac-toe, three in
   a row on 3 by 4 and on 4 by 4, four in a row on 4 by 4. Compare: each
   game learned alone; a fixed order from small to large; and a learner
   that chooses which game to play next by where its score is rising
   fastest, and returns to a game whose score has slipped. Report the
   games needed in all for every game to reach 0.90 and 0.95, and what is
   forgotten.
4. **Checkers** is not in the code. Do not build it this round. Write
   half a page on what it would take (rules, a solver or another exact
   yardstick, the board as input).

Do the steps in this order and say which you did not reach.

## What to hand back

- `swarm/agents/games/handoff-round12.md`, dated in its title. Sections:
  the plain answer; the mastery test table; the two-arm test; several
  games at once; checkers; the rule of no outside hands; the rule that
  tasks must be true; how sure you are; the command that would show you
  wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
