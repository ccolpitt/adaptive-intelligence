# Proposal: what "mastered Connect Four" should mean

Status: proposed by c4-zero on 2026-12-12. Nothing existing was changed: the current
definition (0.90 against every opponent on the ladder), the reference players and the
promotion gate are untouched.

## The problem with today's bar

Mastery today is 0.90 against every rung of the solver ladder. No known player gets
there. The best reference, a solver looking ten moves ahead, scores 0.830 overall, and only
two of the six rungs reach 0.85. A bar that nothing can clear cannot tell us when to stop,
and it cannot show progress near the top. Also, the champion's 0.705 was picked as the
best of 220 tries on 14 fixed openings; on 120 openings nobody chose on it scores 0.600.

## Proposal: master means two things, both measured on positions nobody chose a policy on

**1. It plays as well as a program that looks eight moves ahead, from one look.**
Score on the 120 fresh openings of ladder version 2 at least 0.74, with no search. That is
the eight-ply solver's own score there (0.737). Today's champion: 0.600. With a 200-position
search the same network already reaches 0.815 on the old ladder, so 0.74 without search
is hard but not out of reach. This keeps the existing yardstick and gives it a top that a
known program really sits at.

**2. It almost never throws away a result that the game allows.**
Take positions of 18 to 24 stones that arise in the policy's own play. The game is solved,
so each legal move has an exact result under perfect play (win, draw or loss for the
player to move). The policy keeps the result when its move reaches the best result any
move reaches. Measured on positions where moves differ in result ("decisive" positions,
about 44% of them), mastery is **at least 0.90 kept**, and at least 0.97 over all
positions. Use at least 2,000 positions (about 22 minutes on one core), so the
estimate is good to about 0.02.

Both must hold. The first covers play from the start of a game against searchers; the
second covers whether the moves are right in the way the game defines "right".

## Measured today

| Player | decisive positions kept | all positions kept | positions |
|---|---|---|---|
| random mover | 0.320 (203 decisive) | 0.655 | 400 |
| champion pol-00190, one look | 0.749 (354 decisive) | 0.889 | 800 |
| fresh-opening ladder score, same champion | 0.600 (against 0.737 for eight-ply solver) | | 1,440 games |

Positions come from the champion playing both sides after four random opening moves, with
15% random moves after that; one sample (seed 11). Script:
`swarm/agents/c4-zero/exact_agreement.py`; results `out/agree_*.json`. The exact solver
answers a position of 18 stones in about 0.65 seconds; at 14 stones one position took over
100 seconds, so this yardstick cannot yet reach the first ten moves of a game.

## Why this is honest and reachable

- The ceiling is known. A perfect player scores 1.0 on part 2 by definition. Nothing in
  part 1 asks for more than a known program already does.
- Both parts use positions the policy was not selected on, which removes the 0.04 to 0.06
  that picking the best of many gives to a score.
- Small gains are visible: part 2 moves from 0.32 (random) to 0.75 (champion), so the
  top 0.75 to 0.90 is well inside its range.

## What it does not show, and what I assumed

- Positions in part 2 are from the policy's own play, so a policy that never reaches
  certain kinds of position is never asked about them. A second sample from the solver's
  play (a depth-4 solver against the policy) would cover that; not done.
- Early-game positions (under 16 stones) are not covered, because the solver in this
  repository is too slow there. A faster exact solver would close that gap; I did not write
  one. For the opening, only the fresh-opening ladder speaks.
- The thresholds 0.74 and 0.90 are judgments, not measurements. 0.90 is chosen because it is
  0.15 above the champion and still allows one costly mistake in ten costly positions. One policy and one seed were measured.
- "Kept" counts only the result class (win, draw, loss). It does not reward winning faster.
