# notes (stream, round 8) -- started 17:53 UTC, stop by 20:20 UTC

- Code: growing_networks/work/stream/sl8.py (private numpy BPTT, not run_stream; says why in docstring). Gradients checked by finite differences (sign check 61/61).
- Naming: "win k" = k delayed input lags, so the network sees k+1 symbols (win3 = 4 symbols: a, op, b, '=').
- Tuning seeds 9100-9102 (never reported). Reported seeds 8100+.
- Tuning picks, last symbol only (3/3 mastered, cheapest): none/win2 fail even at 64 hidden; win3 24 lr .06; win4 24 lr .06; full 16 lr .06; own 64 lr .03; fixed (lang.Net) 24 lr .05.
- 18:04 sm001 started (step 1).
- 18:58 all six experiments sm001-sm006 done; handoff written. Nothing running.
