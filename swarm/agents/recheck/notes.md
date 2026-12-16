# 20261216 Notes, `recheck` (round thirteen)

- Code: `growing_networks/work/recheck/`: `rc.py` (runner for k1, l4, k3, e1, c2, m2, tuned, tuned1, c2b), `rcop.py` (copy of oneprogram/op.py plus knobs `wd` and `practise_all`), `register.py`, `report.py`, `m2_baseline.py`, `run.sh`, `all.sh`, `tables.md`, `rows_*.json`.
- Pilot: seed 13790 only, never reported. It showed that the faithful arms need both settings of the old-weight step (0.3 and 1.0), and that two of the six tasks of the E1 sequence were not learned.
- Registered and reported: rc01 K1, rc02 L4, rc03 K3, rc04 E1, rc05 C2, rc06 M2, rc07 and rc08 (tuned sizes), rc09 (longer retraining). rc07 to rc09 were added after seeing rc01 to rc06 (declared in their records).
- Seeds: 13700-13709 (rc01-03), 13710-13739 (rc04), 13740-13759 (rc05, rc09), 13760-13779 (rc06), 13780-13789 (rc07, rc08).
- Ran on core 9 with OMP_NUM_THREADS=1; nothing is running; no weight files.
- Handoff: swarm/agents/recheck/handoff.md.
