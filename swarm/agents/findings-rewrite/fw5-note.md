# fw5 note: Parts 4, 5 and 6

Written file: `wiki/findings-parts/part-04-05-06.md` (15 findings: D2, D4, D3, D1, D5, D7, D6, J6, E1, E2, E3, K3, F1, F2, F3, ordered by time).

## Not found
- Time of the coordinator's repeat of J6 (0.977, 0.932, 0.989; 97 to 100% of neurons firing) and of the coordinator's repeat of K3 (five other random starts). Not on the board. J6 is dated by the instructions handoff (00:56 UTC, 13 December); K3 by the chooser report (03:12) plus the coordinator's whole-ladder file (`ladder_ratio.json`, written 14:22 UTC).
- The number "8" in "10, 8, 4 and 0" (D5, `Findings.md`). The only repeat found is `c002b` by the agent `core` (23:40 UTC, 12 December): signed gate 10 of 10, 0-to-1 gate 0 of 10, extra inputs 4 of 10; it had no per-task-output arm. The finding says "coordinator"; I wrote `core`.
- Experiment times for D1's tic-tac-toe and stones pieces come from the experiment records (verdict times); no separate report time exists.
- Which seeds the number-relation 40 tasks use for "whole right" in the coordinator's rerun; only accuracy was given.

## Where sources disagree or are unclear
- D1 says "four agents"; the four comparisons come from three agents (growth: gr020, gr023; bridge: exp-050; tasks: t015). I wrote three.
- D5 cites `s004`, `s006` for "six number tasks shared one number output"; the shared-io handoff gives `s007` for that and `s004` for two skills on one yes-or-no neuron; `s006` is hard gates.
- D6 cites `s009`, `s010`; the shared-io handoff gives the 0.83 to 0.86 figure to `s008`, the rise with number trained to `s009`, and `s010` is the forty-task experiment. I listed s008 to s011.
- D7 cites `s002`; the handoff gives 0.52 against 0.61 to `s005` (structured family, free labels), and says `s002` was a nearly empty test (1.00 with all questions). I cite both.
- K3 says round three cost 5.7 times; B4 in `Findings.md` says 5.6 to 6.5 times.
- F3's "every winner kept tasks apart (s000)" rests on one handoff line ("100% feed it from the inputs only and let it feed only the current task's output (50% each)"), which I read as 100% of winners against 50% of random draws.
- J6: the handoff headline gives the one-number offset with inputs as 0.95 (`i007`) and 0.94 (`i008`); I used 0.94 as in `Findings.md`.
- J6 explanation of why one signed number helps is the registered hypothesis (the instruction should say which offsets are near each other); it was not tested separately, and I said so. I added two facts from the handoff that `Findings.md` omits: the nearest-copy baseline of 0.74 for the one-number offset, and the share of held-back number tasks right on every question (57% against 13%).
- Round numbers: l002 (01:08) and t001 (00:58) are round one; l010 to l014 (03:33 to 03:40) and s100 (04:44) are round two by the handoff start times.
