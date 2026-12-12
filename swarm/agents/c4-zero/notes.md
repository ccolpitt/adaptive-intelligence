Start Sat Dec 12 10:28:39 UTC 2026

# c4-zero notes
Start: 2026-12-12 10:28:29 UTC (date -u). Hard stop 12:58 UTC.

- 10:30 merged swarm/openings into swarm/c4-zero (conflicts: registry via merge_registry.py; cycle_loop.py and policy_value.py both settings kept). 
- exp-030-random-openings verdict: inconclusive (ladder 0.409 vs 0.378, +0.031; off-dist take-win 0.489 vs 0.333, block 0.723 vs 0.630; own-play take 0.667 vs 0.695, block 0.787 vs 0.838).
- Full pytest on merge: all dots to 100% (no summary line: log written under a shell that ended; rerun pending).
- 10:30 main run exp-034-c4-from-nothing-main (cores 0,1,2, exact speed settings), 10:32 par run exp-035 (cores 8,9,10, selfplay_workers=3). Both from the same seed 301. Stores swarm/agents/c4-zero/runs/{main,par}/store, logs runs/*/log.txt. resume.sh [main|par|both].
- Mirror augmentation is ALREADY on in the recipe (mirror_augmentation=True), so that candidate was not a change.
- 1x1 conv heads (item 0g) implemented in worktree .worktrees/c4-zero-head (branch swarm/c4-zero-head) as head_kind="conv1x1", off by default; 4 tests pass; exp-036-conv-heads registered there. Separate worktree because editing harness files under a live run is unsafe (spawned workers re-import them).
- cycle 0: main 7.1 min, par 4.1 min.
- 12:42 final: handoff written; par cycle 21 (0.46 best), head cycle 22. verdicts: exp-030-random-openings, 034, 035, 036 all inconclusive.
