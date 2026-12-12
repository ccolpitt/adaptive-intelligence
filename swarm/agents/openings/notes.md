# Notes (openings)
Start: Sat Dec 12 00:44:51 UTC 2026 (deadline 03:14 UTC)

## Log
- 00:45 read docs; found: policy ids are allocated by counting lines of `<store>/archive/index.jsonl` with prefix `<lineage>-pol-`; the champion is a fold over `<store>/archive/events.jsonl`; checkpoints at `<store>/checkpoints/<lineage>/`. All are under the store root passed to `run_cycles`.
- Collision proof: each run gets its own store root (`runs/<arm>-s<seed>/store`) AND its own lineage id (`ri-<arm>-s<seed>`), so no file path is shared between runs. Nothing writes to the main `store/` during a run; the shared registry (`store/registry/experiments.jsonl` in the worktree) is written once, before launch, by `register`, and the run command only reads it.
- Code change: `PolicyValueConfig.random_opening_max` (default 0) in harness/agents/policy_value.py, mapped from the rubric in harness/cycle_loop.py. Off = no random number drawn. Verified identical to the commit before the change (4 games with training: same buffer size, same buffer checksum, same weight checksum: 168, 2120.0, -12.0525). Tests added in tests/test_policy_value.py; full suite passed (all dots, no F) before launch.
- Timing: a full cycle with the 200-position-search score every cycle took >30 min on this machine (killed unfinished); a self-play game costs ~2 s early. So the per-cycle search-allowed ladder score was dropped (eval_budget 200 -> 0; measurement only, stated in the registration). 
- Registered exp-030-random-openings. Cycles per run: 18 (a guess, ~10 min per cycle estimated from exp-028's log at roughly 9-10 min, so about 3 h; check after the first cycle).
- 01:16 UTC six runs launched, cores 5-10, resume.sh in this folder.
- 03:00 UTC: runs alive, 5-7 cycles each; handoff.md written; commit b753c85 on swarm/openings holds the code and registration.
