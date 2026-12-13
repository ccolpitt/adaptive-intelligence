# combine notes
Started 2026-12-12 23:18 UTC (date -u said 23:18:41). Deadline 01:48 UTC.

## Log
- 23:19 read all rules. Built growing_networks/work/combine/cmb.py (combined learner), pilot.py, tune1.py (tuning seeds 100-102).
- Tuning: penalty on mean |gate| (lam 0.3, 1) breaks mixed lessons (many failed phases); lam 0.03/0.1 neutral to harmful; starting old tasks' gates off (old_init 0) vs on (0.8) makes no clear difference. Defaults lam=0, old_init=0. Logs tune1_first.log, tune1.log.
- Pilot: shared-answer arch needs about 30 hidden for 32 random tasks together (round four's per-task-answer arch: 11).
- 23:36 launched cmb001 (main, seeds 500-509, resumable rows file cmb001_rows.jsonl). Next: cmb002_sparse.py, cmb003_grow.py (written, not yet run; one core, so sequential).
- 00:40 All done: cmb001 to cmb005 recorded, handoff written. See swarm/agents/combine/handoff.md.
