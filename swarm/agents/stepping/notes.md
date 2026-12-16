# 20261216 notes, stepping
- Wrote st.py (plain learner: 16 tanh neurons, Adam 0.1, stall growth 8, exposures = steps x training questions).
- Calibration (seeds 12290-12299): every bank task of at most 700 questions learns alone in under 1 s. One timing pilot of 3 links on seeds 12290-91.
- Registered st001-st003, ran 70 links x 12 starts (6 min). st001 refuted. Registered st004 after seeing main results (replication, 17 children, 40 new starts 12220-12259).
- Clearest both cheaper and more durable: two_steps -> three_steps. Handoff in handoff.md.
- st004 children: n_equal,count4,count6,parity4,abs_diff,max4,equal3,any_row_full,mirror_lr,echo,count5,and4,or4,add4,within_one,right4,three_steps.
