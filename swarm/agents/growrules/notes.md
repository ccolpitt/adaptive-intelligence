start 23:18 UTC, deadline 01:48 UTC
killed pilot 436045
chain pid 436619 started Sun Dec 13 23:34:04 UTC 2026
# growrules notes (round eleven, started 23:18 UTC 13 Dec)
- Code: growing_networks/work/growrules/{gr.py (network, growth, removal), exp.py (runs), register.py, report.py, chain.sh}.
- Network: slots + masks; adding ('a') or product ('p') neurons; layers=2 for B2. Adam lr .03; BCE per node (calc,B1,B2: 'sign' criterion, as K5/L2) or softmax (sumdiff, compare: 'argmax', symbol vectors shared across slots, as round 8).
- Pilot (seeds 1-3, before registering): calc p/B1 p/B2 p grow to 4/3/8-9 neurons (matches K5/L2). Weight decay 0.01 reproduces M2 (sums .45-.79, compare .86). Pull .0004 during growth blocks fit on sums -> registered pull is 1e-4.
- Registered gr01..gr04 at 23:34. Chain started 23:35 (pid in growing_networks/work/growrules/chain.pid): gr01 -> gr02 -> gr04, logs gr0X.log, results/gr0X.json, resumable (rerun chain.sh).
- Report: python report.py gr01 gr02 gr04 --register  (after all done) -> tables.md
chain2 (gr05) pid 459387 waits for chain.done
