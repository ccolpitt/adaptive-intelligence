# Proposal: evaluation version 2, scored on openings nobody chose a policy on

Status: proposed. Nothing has been switched over. Version 1 stays the definition for
every existing score and for promotion until a person decides.

## Why

The champion's 0.705 is the best of 220 tries on 14 fixed openings. Scored on 120
openings that no choice was ever made on, with the same code and the same six opponents:

| Player | Version 1 (14 openings, 168 games) | Fresh (120 openings, 1,440 games) | Fresh two-move (42) | Fresh three-move (78) |
|---|---|---|---|---|
| champion, one look | 0.705 | **0.600** | 0.659 | 0.568 |
| solver, 1 ply | 0.277 | 0.317 | 0.294 | 0.329 |
| solver, 2 ply | 0.560 | 0.486 | 0.518 | 0.468 |
| solver, 4 ply | 0.488 | 0.531 | 0.528 | 0.533 |
| solver, 8 ply | 0.717 | 0.737 | 0.722 | 0.745 |
| random / centre column | 0.000 / 0.021 | 0.000 / 0.023 | | |

On version 1 the champion sits 0.217 above the four-ply solver and 0.012 below the
eight-ply solver. On the fresh openings it sits 0.069 above the four-ply solver and
0.137 below the eight-ply one. The two-move figure (0.659) agrees with `verdict`'s 0.662
on 28 other two-move openings. The three-move openings are harder for the champion and
not for the solvers, which is new. (One policy; each number is one deterministic run.)

## What version 2 is

* The 14 version 1 openings, in version 1's order, scored in the same call. The standard
  score equals the version 1 score to the last digit (tested: `tests/test_ladder_v2.py`;
  champion 0.7054 and solver-8 0.7173 reproduced here).
* All 42 two-move openings that are not in version 1, and 78 three-move openings drawn once
  with seed 20261212 (after removing the 158 that the sizing probe looked at), frozen in
  `harness/tasks/connect4_ladder_v2.py`. The headline is the 120 fresh openings: 1,440 games.
* Same opponents, same scoring, same single look. Version 1 is not edited.
* Rule of use: nothing that chooses between policies, checkpoints or settings may read the
  fresh groups. If one is used to choose, it is spent; draw the next one (seed 20261213, ...)
  and publish it as a new version.

## How many games, and why

Play is deterministic, so a game is fixed by (opening, seat, opponent depth): more games
means more openings and nothing else. Measured on 200 openings (champion and a copy with
its weights nudged), 12 games per opening:

* One game's standard deviation is 0.468, but 14.5% of its variance belongs to the opening,
  so the 12 games of an opening count as about 4.6 independent games, not 12. Version 1's
  0.09 floor treated its 168 games as independent. Fourteen openings really detect
  0.08 to 0.17.
* The standard deviation of one policy's score from the luck of 120 openings is 0.0154.
* To call a 0.05 difference at one-sided 95% with 80% power, comparing two policies on the
  same openings, a score difference needs about 2.49 standard errors. That takes 120
  openings if the two policies' per-opening scores correlate at 0.24 or more. The champion
  and its changed copy correlate at 0.76 (detectable: 0.027). Policies with no correlation
  need 157 openings. 120 was chosen as the point where ordinary pairs of related policies
  are covered; if a pair turns out to be uncorrelated the floor is 0.054.
* Cost, one core, no search: the champion's 1,608 games took 109 seconds; the four-ply
  solver 124 seconds; the eight-ply solver 24 minutes. With a 200-position search on top the
  version 1 ladder (168 games) took 330 to 630 seconds, so 1,608 games would take roughly
  1 to 1.5 hours (extrapolated, not measured). Score fresh openings for chosen policies only,
  not every cycle.

## Decisions for a person

1. Adopt version 2 as the reported number (headline = fresh), keeping version 1 for
   promotion and for continuity? Or leave it unused?
2. Whether the promotion gate should ever read fresh openings. Recommended: no, never
   (that is what keeps them fresh). Use a separate, rarely-read third group for gating if wanted.
3. Whether to mix three-move openings into the headline. They are harder for the champion
   and unlike version 1's. They are half of the sample size, so dropping them roughly
   doubles the floor, but the fresh two-move openings alone are only 42.

## Files

* `swarm/agents/connect-four/eval-v2/eval-v2.json` (definition; loads with the project's
  `Evaluation` class; NOT copied into `store/tasks/` because publishing there normally
  makes it current; to publish without switching, use `register_evaluation(..., make_current=False)`)
* `harness/tasks/connect4_ladder_v2.py`, `tests/test_ladder_v2.py` (branch `swarm/connect-four`)
* `swarm/agents/connect-four/out/v2_*.json` (reference scores, including every fresh
  opening's score), `out/size_v2.json`, `variance_probe.py`, `size_v2.py`, `ref_v2.py`
