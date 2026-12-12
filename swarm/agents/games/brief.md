# Brief, round four: `games`

**Read first** (all in the main folder
`/local/home/cmcol/projects/adaptive-intelligence`): `swarm/README.md`,
`swarm/ROUND3.md`, `swarm/ROUND4.md`, then `wiki/Connect Four.md`, and the
handoffs `swarm/agents/bridge/handoff.md`, `swarm/agents/c4-zero/handoff.md`
and `swarm/agents/c4-methods/handoff.md`.
**Your name on the board:** `games`.
**Your working copy:** `.worktrees/games`, branch `swarm/games`. It already
contains every Connect Four branch from rounds one to three, merged. Work and
commit only there. Post to the board in the main folder.
**Your processor cores:** logical 1, 2, 9 and 10 (two real cores).
**Experiment ids you may use:** `exp-060` to `exp-069`.
**Time:** 150 minutes. Runs may outlast you; make them detached and able to
resume.

## Background

The Connect Four policy is good: it beat the person three games out of
three. A network now gets from random weights to that level in about ten
hours. The person and the coordinator agree that training it further for
its own sake is not the point. The point of this project is whether
learning one thing makes the next thing cheaper.

The person's request: **start with a simpler game, three in a row or
tic-tac-toe, and reuse those neurons to win at Connect Four. Then interleave
the games, so that one network plays both.**

Round three tried this with a simple learner and found one real result and
one gap (`swarm/agents/bridge/handoff.md`): tic-tac-toe halved the games
needed for a small falling-piece game, but every Connect Four run stayed at
the level of noise, so the last step could not be measured. The simple
learner never gets Connect Four off the ground. The search-trained recipe
does (`experiments/exp_035_parallel_selfplay.py`; 0.20 on the yardstick
after about 2,000 games).

## What to do, in order

1. **Make sure the merged branch is sound.** Run the whole test suite once.
   Report the count. If something fails, fix that first.
2. **One network body that works on any board size.** The convolution body
   already does. The two outputs do not: they are tied to 6 by 7. Use the
   outputs that keep the board's shape (`head_kind`, from round three), or
   your own design, so that the same body and as much of the outputs as
   possible serve a 4 by 4 board with three in a row and a 6 by 7 board
   with four in a row. Say exactly which weights are shared between games
   and which are per game.
3. **The carry-over measurement.** With the search-trained recipe and the
   fast settings on:
   - train on the small falling-piece game (three in a row on 4 by 4) to a
     high exact score, and note the games it took;
   - then train that network on Connect Four, against a network started
     from random weights, same recipe, same budget;
   - at least three runs of each, registered first, with the prediction
     stated in games needed to reach 0.20 and 0.30 on the yardstick.
   The two arms must differ only in their starting weights.
4. **Does it keep the small game?** After Connect Four training, score the
   network on the small game again. Then the person's second request:
   **interleave.** Train one network on both games in turns (for example
   alternate cycles, or a share of each cycle's games) and report both
   scores over time against two separate networks given the same total
   number of games.
5. **Tic-tac-toe as a first rung** before the falling-piece game, if time
   remains: three games in a row.
6. **Score the two finished long runs.** `swarm/agents/c4-zero/runs/par` and
   `.../head` hold networks at about the champion's level. Score the best
   of each on the 120 fresh openings and with the exact-result measure
   (`swarm/agents/c4-zero/exact_agreement.py`). It takes minutes and it is
   the honest comparison with the champion (0.600 and 0.749).

## Limits

Never edit an existing evaluation definition, the reference players or the
promotion gate. The score of record is the policy with no search. Never
commit weights. Do not push. Do not touch the run `head`, which is still
training on cores 5 to 7.

## What you hand back

`swarm/agents/games/handoff.md`, written so the person can read it. Lead
with the carry-over numbers: games needed for Connect Four with and without
the small game first. Then whether one network can hold both games. Then
what is still running and how to check it.
