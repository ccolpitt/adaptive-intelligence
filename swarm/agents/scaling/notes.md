start 17:53 UTC; deadline 20:23. core 1 only.
- code: growing_networks/work/scaling/sc.py (teach2: unrelated's learner + switches; reproduces unrelated's compute exactly: 366568832 / 1340767424 / 7025840000 for c_ops 4/8/16 seed 200), sc2.py (+pool_q), arms.py, arms2.py, run_arm.py, run_arm2.py, bill1.py, rep.py, rep2.py (writes results).
- BUG caught: `from ul import *` overwrote HERE; first output landed in unrelated/ and was moved (res/, sepcache.json). Fixed with MYDIR.
- sc001 supported (bill). sc002 refuted (cheaper tests/lessons). sc003 damage running, sc004 wider replay queued (chain_d.sh waits for chain_c).
- 18:25 chain_c running. les_wrong_n1 at 16 tasks killed (fails to learn, 4000 steps x stages).
