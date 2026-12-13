# copyadapt notes (round 9, started 19:50 UTC 2026-12-13, core 1)
- Code: growing_networks/work/copyadapt/ (cdl.py, cdh.py = copies of decide's learner/families with an `act` column mask; ccopy.py = Cpy class, copy variants).
- Design: copied neurons (rows) start equal to originals and read effective outputs; originals frozen; new head STARTS as old task's head (warm_head), fresh neurons 16.
- Finding while building: without the warm head, B3 after B1,B2 takes 550 steps (copy all); with it 75 steps. lr 0.03 for copies (0.1 destroys).
- Open-weights reference (teach_sequence, N=64, lr .03): B2/B3/B4 take ~100/90/130 steps; total ~2.1e9 (S1 1.2e9, fresh_w 0.8e9 by decide's ledger).
