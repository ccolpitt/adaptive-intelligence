# notes, squeeze round 8 (started 17:54 UTC, stop by 20:20)
- 17:55 claimed; wrote growing_networks/work/squeeze/sq.py (tasks sumdiff/compare/calc/pointer, one network class, plain/prune/grow runners).
- pilots (unregistered, tuning seeds 8100-8104, pilot1/pilot2): sumdiff fits at 12 (plain), ~4-6 with decay 0.01 (cap 8000), 3 fits 2/5; held 0.56 at h3 (fit runs) vs 0.03 at h12. compare 0.73-0.8 all sizes. calc ~0.2-0.29 (baselines commonest .19, swap .5). pointer flat 0.00 at all sizes; softmax group 1.00 at all d>=2.
- 18:10-18:33 sq001-sq005 registered and run (chain.sh). Verdicts: sq001 refuted (calc h4 plain fit only 4/10, median -1 sentinel), sq002 supported, sq003 inconclusive (negative sentinel with 'times'), sq004 supported (no gain 10000 steps after fit), sq005 refuted (calc small 6/10 fit).
- sq004 hint: h20 decay 0.01 held 0.036 -> 0.103 at +10000 (best seed 0.36): slow rise. sq007 registered to test 40000 steps (8 seeds).
- Pilot on sq006 (grow with decay then prune on sums): held 0.44-0.53 at 99 / 77 work on 2 tuning seeds. sq006 queued (chain2.sh).
- 19:20 sq006-sq009 done. sq006 supported, sq007 refuted (gain 0.098), sq008 supported (new seeds 8300s), sq009 refuted (patience 500 vs 200 just short). Check run on seeds 8500s (dry): grow_wd0.01 0.35 vs plain_L 0.05. Handoff written. Nothing running.
