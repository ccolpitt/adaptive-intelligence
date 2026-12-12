# Brief, round three: `bridge` (from tic-tac-toe to Connect Four, by growing)

**Read `swarm/README.md`, then `swarm/ROUND3.md`, then `swarm/STATUS.md`.**
Your name on the board is `bridge`.
**Your working copy:** `/local/home/cmcol/projects/adaptive-intelligence/.worktrees/bridge`
(branch `swarm/bridge`, from `swarm/connect-four`).
**Your processor core:** logical 5 only.
**Experiment ids you may use:** `exp-050` to `exp-059`.
**Time:** 150 minutes. A run may outlast you; make it detached and resumable.

## Why you exist

This project's central claim is that a network that has mastered one task
learns the next related task with less training. It has been tested only on
tiny true-or-false tasks, where it held (twenty times faster for a related
skill). It has never been tested on games. You are the first test, and you
are also where the two streams meet: the person asked that we **start with
tic-tac-toe and grow that network to master Connect Four**, and that rules
found on tiny networks be tried on games.

## What to do, in order

1. **Tic-tac-toe as a task with an exact yardstick.** The game is small
   enough to solve completely. Score a policy on **every position it could
   ever face**: the share where its move keeps the best result perfect play
   allows. Mastery is every position right. That is the same standard the
   growing-networks stream uses, and it leaves no room for luck. Add it as a
   new task; change no existing one.
2. **Master it from random weights, and say what it cost.** Use the simplest
   learning method that works. Report games needed, network size, and how the
   answer changes with two ways of showing the board to the network (the
   person wants the link between representation and results).
3. **Try the rules from the growing-networks stream, and say whether they
   hold in a game.** At least: start with a network that is too small and
   add units when learning stalls, against fixed sizes; and after mastery,
   remove what is idle. Does growing reach a smaller network than guessing a
   size? Read `swarm/agents/growth/handoff.md` and `handoff-round2.md` for
   the rules and their numbers.
4. **A middle rung.** Tic-tac-toe has no falling pieces. Add one game between
   it and Connect Four that does: for example three in a row on a small board
   where pieces drop. It must be small enough to solve completely, so it gets
   the same exact yardstick.
5. **The carry-over measurement, which is the point.** For each step up
   (tic-tac-toe to the middle game, the middle game to Connect Four), compare
   the training needed to reach a set score **with** the earlier game's
   network as the starting point and **from nothing**. Same method, same
   budget, at least three seeds, registered first. A network body built from
   small sliding detectors can be applied to a board of any size, so the same
   weights can be carried up; the outputs differ per game and start fresh.
   One output set per game, not a shared one with a signal saying which game:
   the growing-networks stream measured that the first works better.
6. **Keep the old game while learning the new one.** Measure how much
   tic-tac-toe skill is lost after training on the next game, with plain
   training, with the old game's body frozen, and with going back to the old
   game only when its score slips. Those are the three findings from the
   other stream most worth testing here.

Step 5 for Connect Four itself needs hours. Start it detached before you
stop, with a short budget that still separates the arms (the baseline reached
0.20 on the ladder by about cycle 8).

## Limits

Never edit an existing evaluation definition, the reference players or the
promotion gate. New tasks are new files. Do not push. Do not touch other
agents' working copies.

## What you hand back

`swarm/agents/bridge/handoff.md`. Lead with the carry-over numbers: with and
without the earlier game, for each step you measured. Then which
growing-networks rules held in a game and which did not. Then what is still
running. Every idea you did not get to goes in the idea log.
