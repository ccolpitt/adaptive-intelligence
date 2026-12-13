# growprune notes (start 21:21 UTC, stop by 23:50)
- Code: growing_networks/work/growprune/gp.py (policy), exp.py (gp01-gp04 boolean tasks).
- Finding while reading code: C2's prune result (gr007) used RANDOM start N(0,0.1), window 200, no gate; the aligned start (gr005) used window 100, gate on, and was never pruned. So "the C2 policy" is two experiments. gp01 runs both.
- Every 3-input boolean task needs <=1 hidden neuron (yardstick), so 3-input tasks cannot test multi-neuron growth. 4-input tasks needed.
- chain1.sh (pid in chain1.pid) runs gp01..gp04 sequentially.
- 22:55: all of gp01-gp11 done and reported; handoff.md written. Check command: growing_networks/work/growprune/wrongcheck.sh TAG SEED.
- Lesson: foreground commands over 2 minutes time out; run in background with a recorded pid.
