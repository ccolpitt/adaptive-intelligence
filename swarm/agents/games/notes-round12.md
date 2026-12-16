# 20261216 Notes, games agent, round twelve

## Mastery test, no thinking (obtained 16 Dec 2026 about 00:30 UTC)
Champion connect4-L5-pol-00190, one look, vs perfect-play program (depth-limited negamax, deterministic), each opening played from both seats.
| Solver depth | group | W | D | L | share of points |
| 6 | standard 14 openings (28 games) | 11 | 5 | 12 | 0.482 |
| 6 | fresh 120 openings (240 games) | 113 | 28 | 99 | 0.529 |
| 8 | standard | 15 | 2 | 11 | 0.571 |
| 8 | fresh | 94 | 20 | 126 | 0.433 |
All 268 games: depth 6 -> 140.5/268 = 0.524; depth 8 -> 120/268 = 0.448.
Files: runs12/mastery_d{6,8}_think0.json
Thinking (200 positions): d6 all 0.716, d8 all 0.659 (runs12/mastery_d*_think200.json).
## Later (16 Dec 2026, to 02:00 UTC)
exp-141 (parts first, 6 seeds): game exposures to 0.90 A 105,600, B 6,960, C 143,500 (2 of 6 never); parts cost 303,104 exposures, so B total is 3x A. Durability no different.
exp-143: fewer part exposures (16k, 33k) no help; 106k halves game exposures; total never below A.
exp-142: fixed order forgets (tic-tac-toe 0.77 at end); chooser holds all four in 2 of 4 runs, 33-40k games (alone sum 14,400). exp-144: wider net 3 of 4 runs, 24k-36k games.
Mistakes: used pkill -f on own test script once; chooser v1 stuck on ttt (discarded, runs12/exp142/discarded_v1); target bug 0.09 vs 0.90 fixed before kept.
Handoff: handoff-round12.md
