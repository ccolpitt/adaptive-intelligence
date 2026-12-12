# Handoff: openings (exp-030-random-openings)

Written 01:35 UTC; updated at the end of my time (see bottom).

## What is running
Six detached training runs, one per core, each with its own store and lineage.
Registration id: `exp-030-random-openings` (in the worktree's `store/registry/experiments.jsonl`, committed on branch `swarm/openings`).

All paths below are under /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/openings/

| run | core | lineage | store | log |
|---|---|---|---|---|
| control seed 101 | 5 | ri-control-s101 | runs/control-s101/store | runs/control-s101/log.txt |
| control seed 102 | 6 | ri-control-s102 | runs/control-s102/store | runs/control-s102/log.txt |
| control seed 103 | 7 | ri-control-s103 | runs/control-s103/store | runs/control-s103/log.txt |
| openings seed 101 | 8 | ri-openings-s101 | runs/openings-s101/store | runs/openings-s101/log.txt |
| openings seed 102 | 9 | ri-openings-s102 | runs/openings-s102/store | runs/openings-s102/log.txt |
| openings seed 103 | 10 | ri-openings-s103 | runs/openings-s103/store | runs/openings-s103/log.txt |

Each run: 18 cycles x 200 games, about 10-12 minutes per cycle at the start (later cycles are longer). Started 01:16 UTC; expected end about 04:30-05:00 UTC.

Design: control = the exp-028 recipe unchanged (rubric r005-two-heads-200). Treatment = the same plus `random_opening_max=6` (each game starts with 0 to 6 uniformly random legal moves, not searched, not training examples). One measurement difference from exp-028: the ladder score with a 200-position search is not computed each cycle (it made a cycle take over 30 minutes). The score of record (no search) is computed.

## Is a run alive
Each run's pid is in `runs/<name>/pid`. `resume.sh` prints "alive" or starts any dead run; it is safe at any time and resumes from the last finished cycle (the whole learner state is checkpointed per cycle in `store/checkpoints/<lineage>/trainer.pt`). Exact command:

    /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/openings/resume.sh

The checkpoint is written after the cycle record, so a kill mid-cycle loses at most that cycle (it is replayed). After a reboot, run resume.sh. Progress: `tail -qn 1 runs/*/log.txt`.

## When they finish

    cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/openings
    /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/openings/analyze.py --tactics

It prints the ladder score by cycle, arm means, the difference against the registered prediction, and runs tactics-by-geometry on each run's final policy (one per core 5-10), saved to `results_tactics.json`. Then record the verdict from the worktree with `python -m harness verdict --experiment-id exp-030-random-openings ...`. The registration says what counts: +0.06 on the ladder and +0.10 on both off-distribution rates; a ladder difference under 0.06 is inconclusive. The tactics rates are for the final trained network (last cycle), not the champion.

## State at 03:00 UTC (end of my time)
All six runs alive. Cycles finished: control 7, 5, 5 (seeds 101, 102, 103); openings 6, 7, 7. Cycle time 12-17 min on most cores, 20-24 min on cores 6 and 7 (control 102 and 103), so those two will need about 4 more hours than the rest: expect all done around 06:00-08:00 UTC (18 cycles). analyze.py uses the cycles all six share, so a partial read is possible.
Early numbers (no-search ladder, 3 seeds per arm, from analyze.py): at the last shared cycle 4, control mean 0.145 (0.125, 0.152, 0.158), openings mean 0.196 (0.187, 0.220, 0.182), difference +0.052, below the registered +0.06 and about the seed spread, so inconclusive so far. Cycle 5 and 6 partial: openings 0.226/0.211/0.125 and 0.152/0.265, control 0.149 and 0.229 (one seed each). No contradictions in any run's sanity checks. Tactical rates are not yet measured; run analyze.py with --tactics once the runs finish (or on a partial basis, which costs six cores).

## Checked
- With the switch off, behaviour equals the old code (4 games with training: same buffer and weight checksums). Two new tests; the full suite passed before launch.
- No store collisions: separate store root and lineage id per run; policy ids are counted per store index.
- analyze.py runs on partial data; tactics-by-geometry works on a run's store (tested with a tiny budget).

## Unsure / assumed
- 0 to 6 random opening length is a guess.
- 18 cycles (3,600 games) is short; absolute scores will be low (exp-028 had about 0.2 at cycles 8 to 10). Only the arm difference is the test.
- Both arms use the strict promotion gate; the final trained network, not the champion, is analysed.
