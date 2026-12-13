# notes, decide (round 8), started 17:53 UTC, hard stop 20:23
- Code: growing_networks/work/decide/dl.py (learner), dh.py (families, separate baseline), pilot1.py, sweep*.py.
- Learner: blocks of tanh neurons; per-task private answer weights (head); frozen blocks = protected; ledger as milestone + cached forward of frozen old neurons (also `compute_nc` = uncached).
- 18:05: pilot. "fresh" rule (separate grown nets, frozen) at lr 0.1, n0 12, window 2: ops4 1.0, nested4 0.71, mixed8 0.81 of round-7 tuned separate cost (seeds 100-102). So the control must also be "fresh" (same learner, no reuse), not only round-7 separate nets.
- 19:45 done. Main runs in cache/rows_main_*.json; table_main.txt; handoff.md written. Registered d001-d006 with verdicts. Nothing running.
