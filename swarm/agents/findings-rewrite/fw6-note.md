# fw6 note: Part 10 and Part 11 (`wiki/findings-parts/part-10-11.md`)

Eleven findings written: G1, G2, G5, G4, G3, J3, K7, L7 (Part 10) and H1, H2, H3 (Part 11), in order of time.

## Could not find
- H3: no time recorded and no experiment behind it. The Experiment block says so.
- J3: no board entry. The time is the commit time of `swarm/agents/coordinator/c4_firing.py` (13 December 00:19 UTC). The hypothesis is my inference from G3.
- G3: exact report time not found. I used the 20:30 UTC pause of `par` from `swarm/STATUS.md`. No target time was pre-registered; the hypothesis wording is mine.
- G4: the time of the 4-hour marks comes from file modification times of `swarm/agents/c4-methods/runs/ppo2-s*/scores.jsonl` (15:07 and 15:41 UTC), not from a report.
- H1: the board credits the growth agent (gr011, 03:06 UTC) with finding the slip. The old Findings text says rewriting rules as data exposed it. I kept the old attribution and could not confirm it.
- G1: the person's three games are dated only 2026-12-12 (`wiki/Connect Four.md`); no time.
- Hypotheses for G1, G5, H2 and H3 are partly inferred, because none was stated.
- I link to findings in other parts (B3, B8, A3, A4, K4, L5) that I did not read. Check they say what I imply (B3 carry-over between games, B8 small game first, A4 freezing, K4 and L5 silent neurons).

## Sources disagree
- PPO games per hour: 90,000 (Findings, Connect Four) against 80,000 (STATUS, c4-methods handoff). I kept 90,000 and noted the other.
- Second speed-up (three games at once): "about twice as fast again" (Findings) against 1.8 times (board, time ratio 0.55). Both stated in G2.
- The id `exp-030` is shared by two experiments (`exp-030-random-openings` and `exp-030-search-budget-on-champion`). G2 and G5 cite one each.
