# selfpaced notes (20261213; started 23:18 UTC, stop by 01:48)
- code: growing_networks/work/selfpaced/sp.py (learner + laid-out arms), sp_run.py (driver), summ.py
- tuning seeds 1900-1909 only; evaluation seeds 2000-2009 (ladder), unrelated later.
- runs are ~2 s each (numpy, H=40).
- first pilot seed 1900: sp 2.79e9, fixed_slip 4.73e9, fixed_all 4.48e9, chooser_lp ~2.8e9.
- 23:3x registered sp001 (vs laid-out), sp002 (cheap slip notice), sp003 (extras), sp005 (three ratios). sp004 (unrelated) to register after adaptor written.
- tuning: SP at H=40 ~ chooser (2.8 bn); grown from H0=8, +4 per stall (win 30) costs ~0.85 bn, fresh_w ~0.83 bn (ledger caveat).
- chain go_a.sh runs sp001, sp002, sp005 (pid in go_a.pid; done flag go_a.done). then run sp_extras.py for sp003.
- 23:45 reported sp001-005 (verdicts: sp001 refuted by 7pct vs chooser; sp002,3,4,5 supported). running: abl_tune (sp_ablate.py). next: sp006 (big coin-flip task + give-up), sp007 ablation eval, handoff.
