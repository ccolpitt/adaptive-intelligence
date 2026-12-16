# 20261216 Notes of `qualities` (round twelve), newest last

- 00:14 UTC start. Read ROUND12, brief, sections 0, 0a, 2, 2a of Formal definitions, task bank page, findings M2/P6 (others only skimmed by headline).
- Code in growing_networks/work/qualities/: ql.py (the kit + task sets + network), cell.py (one cell = one task set, one way, one seed), exp.py (driver, resumable, appends to results/NAME.jsonl), analyse.py (tables, correlations), ql_test.py (known-answer checks), register.py.
- Tuning before registering, on seeds 1 to 3 only: learning rates 0.003 (fixed) / 0.03 (grown), grown weight decay 0.003 and wait 60; swapped trivial other-skill tasks (and4, or4, and3 learn in under 10 steps) for harder ones; reader of the world-model score made 5-fold cross-validated.
- Registered q01 (kit checks), q02 (the grid of cells), q03 (early signal) at 00:26 UTC. q02 started 00:26 on core 3 (pid in q02.pid), 10 seeds 12300-12309.
- q01 result: 169 of 170 checks pass; one failure: reading a quantity from a hand-made one-hot hidden layer gave 0.984 (< 0.99) on seed 12301, because the rarest classes (4 of 256 questions each) can be missed by the cross-validated reader.
- 00:50 q02 done (400 runs). Reported q01 (refuted by one check, margin 0.006), q02 (refuted: one of six parts), q03 (supported).
- 01:40 q04 (replication, 20 starts, 800 runs) done: same verdict as q02. q06 (weight size as early signal) supported but only between ways. q05 (capacity control) supported: shuffled-answer control gives the grown network as much forward help.
- 01:52 q07 (reader choice) done: stronger reader reads the untaught network as well, so excess falls; keep the reader to one layer.
- 02:05 handoff written. Nothing running. Files: growing_networks/work/qualities/ (ql.py, cell.py, exp.py, analyse.py, ql_test.py, reader_check.py, register*.py, report.py, results/*.jsonl, tables_*.md).
