# copyadapt notes (round 9, 19:50 to about 21:10 UTC 2026-12-13, core 1)
Done: cp001 to cp009 registered and reported (see handoff.md). Nothing running.
- Code: growing_networks/work/copyadapt/ (cdl.py, cdh.py = copies of decide's learner/families with a column mask `act`; ccopy.py = Cpy class, variants; crun.py = runner).
- Design: copied neurons start equal to originals and read effective outputs; originals frozen; the new head STARTS as the most related old task's head (warm_head), fresh neurons 16, grown when the loss stalls.
- Findings while building: no warm head -> B3 takes 550 steps (copy all); with it 75 to 160. Copies need step size 0.01 (0.1 destroys them).
- Open-weights reference (teach_sequence, N=64, lr .03): B2/B3/B4 take about 90/80/105 steps; total about 1.9e9 (separate fresh_w 0.85e9).
- Copy-all grows geometrically; on the ladder it fails at the 7th rung. Only relied-on-only arms stay near separate networks.
- Choosing (probe over old tasks + switch-off test) is what grows on unrelated tasks (2.1 to 2.3 times separate without it, flat; 14.7 at 16 tasks with it).
- ccopy.py changed after cp001, cp002, cp004 ran (warm-head guard); rows_final reproduces the headline on the final code (see handoff).
