# Handoff: connect-four (round two)

Started 03:05 UTC, written 04:50 UTC. Branch `swarm/connect-four` (from `swarm/verdict`), worktree
`/local/home/cmcol/projects/adaptive-intelligence/.worktrees/connect-four`. Nothing pushed. Nothing is running.

## What a person must decide first

1. **Merge `swarm/connect-four`?** It contains `swarm/verdict` and `swarm/faster-loop` already merged, the fix,
   the version 2 yardstick and the flush experiment. Full test suite on it: 325 passed, 0 failed (one single-core
   run, core 3). `swarm/openings` is NOT merged (its runs are live); its registry line will conflict the same way
   and `merge_registry.py` resolves it.
2. **Evaluation version 2** (`eval-v2/proposal.md`): adopt as the reported number, keep version 1 for promotion?
   The champion's honest score is about 0.60, not 0.705.
3. **Launch exp-033 (flush_denormals)** when the six openings runs end? About 15 core-hours.
4. Whether anyone may turn on `two_head_search` in new runs (recommended yes whenever `eval_budget` or
   `h2h_budget` is used on a two-headed policy).

## Done

1. **Merge of `swarm/faster-loop`.** One conflict, `store/registry/experiments.jsonl`: kept every line from both
   sides in time order (425 lines, all parse). Tests on the merge commit alone were not obtained: the first run was
   spoiled because I edited `harness/parallel.py` while it ran (spawned workers read the new file). The final run
   is on the final code: 325 passed. `swarm/agents/connect-four/pytest_final.log`.
2. **Fix of the "score with thinking" path** (`exp-032-two-head-thinking-path`, registered before the
   measurement, verdict recorded `supported`). New `make_two_head_search` in `harness/budgeted_search.py`;
   `CycleLoopConfig.two_head_search` (default False) used by the score with thinking, the parallel workers
   (`harness/parallel.py`) and the thinking head-to-head. Off: the old path, unchanged (the match still picks by
   visits, the score by value). On: priors from the move head, values from the value head, most-visited move.
   Proof: through the loop's own player builder the champion at 200 positions scores **0.81548 on, 0.66964 off**
   (verdict's correct search 0.81548, old path 0.66964; identical to the last digit; 634 s and 626 s; one deterministic
   run each, so an identity check). Tests `tests/test_two_head_search.py` (6): on equals a hand-built search on 12
   positions; off is a different search and picks different moves on a net whose heads disagree; setting off by
   default; one-headed learners untouched; parallel equals one process. I confirmed the test fails when the flag
   is off in the "equals hand-built" test. Not measured: a full training cycle with the flag on; no run has used the
   faulty path to promote.
3. **Evaluation version 2** (new files only; version 1 and the protected files untouched). `eval-v2/eval-v2.json`,
   `harness/tasks/connect4_ladder_v2.py`, `tests/test_ladder_v2.py`, `eval-v2/proposal.md`. 14 standard openings
   plus 120 fresh ones (42 two-move, 78 three-move) = 1,440 fresh games. Sizing from a probe on 200 openings
   (`variance_probe.py`, `size_v2.py`). Reference scores: `out/v2_*.json`.

   | | version 1 | fresh (headline) |
   |---|---|---|
   | champion | 0.705 | **0.600** (two-move 0.659, three-move 0.568) |
   | solver 1 / 2 / 4 / 8 ply | 0.277 / 0.560 / 0.488 / 0.717 | 0.317 / 0.486 / 0.531 / 0.737 |
   | random / centre | 0.000 / 0.021 | 0.000 / 0.023 |

   Solver depth 10 was not run (about 8 times the eight-ply cost). The standard part of version 2 reproduces version 1
   exactly for the champion (0.7054) and the eight-ply solver (0.7173).
4. **exp-033-flush-denormals, ready, not launched, not registered** (registering happens at launch). Script
   `experiments/exp_033_flush_denormals.py` (register / run / analyze), launcher
   `swarm/agents/connect-four/launch_exp033.sh`. Design: start both arms from `connect4-L5-pol-00190` weights (7% tiny),
   fresh optimizer and buffer; arms `control` (flush off) and `flush` (on), both with `fast_inference`; seeds 201-203;
   12 cycles of 200 games; no search scoring. Measure: mean over seeds of each run's mean no-search ladder score over
   its last 5 cycles; prediction: flush minus control not below -0.04, and flush seconds per cycle at most 0.75 of
   control's. Cost about 15 core-hours (control ~0.3 h per cycle, flush ~0.15 h per cycle, 12 cycles, 3 seeds each;
   scaled from faster-loop's one-core figures, +30-50% on a loaded machine), about 3.5 hours with six cores. A 2-game
   plumbing check ran (scratch store, 2 cycles per arm): both arms start at 0.705 and produce records; `analyze`
   reads them. That was a plumbing check, not a training run. The test can only see a drop of 0.04 or more.
5. **The id clash** (`id-clash.md`) and `merge_registry.py`. Short answer: the registry uses whole id strings, so
   nothing is overwritten; rename nothing; keep both lines in time order; say the full id from now on; claim
   numbers on the board before registering. Next free number: `exp-034`.

## Assumed / unsure

* Variance figures come from one policy and a perturbed copy of it (weights plus 5% noise) on 200 openings; the
  correlation between two truly different policies is unknown (the threshold is 0.24).
* The champion's three-move score was 0.556 on the probe's 158 openings and 0.568 on the 78 frozen ones: ordinary
  spread between opening sets.
* The runtime figures for exp-033 are extrapolated. The first run of the probe's champion pass took 1,842 s while
  sharing the core with two other jobs, then 566 s alone: timings here depend on load.
* I read `.worktrees/openings`'s registry file and git log once (read-only) to check the id clash timing.

## Next

1. Decide the four points above. 2. When the six runs end (cores 5-10 free): `launch_exp033.sh`, then
`exp_033_flush_denormals.py analyze`. 3. Score the final policies of the six openings runs on version 2's fresh
openings (bare, minutes each). 4. Measure the champion with a 200-position search on the fresh openings
(about 1 to 1.5 h on one core, extrapolated). 5. Flip `two_head_search` on in the next run that uses `eval_budget`.
