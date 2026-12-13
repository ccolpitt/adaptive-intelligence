# fw3 note

File written: `wiki/findings-parts/part-02-07-08-09.md` (Parts 2, 7, 8, 9; 18 findings: B1, B2, B3, B8, J8, I1, I2, I3, J9, K6, L3, M3, M5, K2, L1, M1, N1, N5).

## Times
- All times are the experiment result or board/handoff times, given as "about" (no finding has its own write-up time). Round-three-and-later dates come from `growing_networks/records/experiments.jsonl`, the game/perception registries and the handoffs.
- B1 and B2 combine experiments from rounds one to three; I gave the time of the earliest result (gr006 00:57; t009 04:21). K6 was run in two parts around the restart; I gave the handoff time.

## Not found / not checked
- The coordinator's rerun times for B3, I1 (none exist), and the exact script paths of `exp-070` to `exp-079` (I gave glob patterns, not checked file by file).
- The seeds and the exact tasks of gr006 (I described them as three true-or-false inputs a, b, c from the tasks and growth handoffs; the script was not opened).
- The source of "the small game fell to about 0.80" in B8 beyond the games handoff (0.79 to 0.82 at 2,400 games); I wrote "about 0.80".
- The record for "the first bracket task after the calculator task: 153 against 2,816" is for the one-neuron-per-number code (`t014_table.txt`); other number codes differ (113 against 2,427 binary; 2,224 against 4,114 magnitude).

## Sources disagree
- B2: the old finding says bracket tasks 2 to 4 took 0.8 to 1.1 times the steps in both `t014` and `t009`. The `t009` handoff shows bracket task 3 after tasks 1 and 2 learned on only 1 of 3 runs, and bracket task 4 after 3 taking 18,700 to 20,700 steps against about 5,200 from nothing. I separated them.
- L3: the old finding says the line-patch body "did not help" (68.9% against 61.8% control). The handoff says it is +2.3 over scratch (66.6%), inside run spread, and +7.1 over the shuffled control. I gave all three numbers and said the gain is inside the spread.
- I2: `exp-073` prediction text said about 60,000 weights; the body has 84,000.
- I2/I1: "How sure" was not stated in the old I2; I wrote Fair for the reader tests and Thin for the direct route.
- Part 2 intro cites B6 and K1, M3, N5 (written by other writers) as links only.
