# ladder notes
Start: Sat Dec 12 20:41:58 UTC 2026 (150 min budget, ends 23:11 UTC)

## Log
- 20:52 l001 started (flat/deep climb and alone, binary seeds 200-209 then onehot). Code: growing_networks/work/ladder/lcore.py (copy of r3_climb.py + accounting + reuse + deep). Validated: identical steps/new nodes/work to r3_climb.py on seed 10 binary through 'add'.
- 21:05 l002 (prune + protected scorer) registered, run, reported: refuted (connections 0.94 median).
- 21:13 l003 (number of sources) registered, running niced.
- 22:55 finished. l001 (binary 10 runs, onehot 5), l002, l003, l004, l005 all reported. See handoff.md. Ended 22:55 UTC (133 min).
Round five start: Sat Dec 12 23:18:45 UTC 2026
## Round five log (core 4; times UTC)
- 23:19 start. Read rounds 3-5, round-four handoff. Code: growing_networks/work/ladder/l6core.py (cross-entropy; pilot + keep rule; compute P counted on needed nodes only), l6shared.py (shared yes/no + 14-node number output, signed gate per task), l6_run.py (runner, resumable, results in l6_results.json), l6_collect.py (tables, --curve), l6_register.py (l006, l007, l008), l6_chain*.sh (queues).
- Registered: l006-ce-climb, l007-pilot-keep-best, l008-shared-outputs-ladder.
- 00:10 grid on seeds 300-302 done (11 rules). No rule beats the 16-alone control on compute (best P ratio 1.43 for 8:8). Note: alone:flat under cross-entropy fails calc at the 6000-step cap in 2 of 3 runs, so I added alone arms with a 20000-step cap (alone:*:ce:20000) as the proper control.
- Results file l6_results.json is written by ONE process at a time (chains are sequential). Do not start another runner while a chain runs.
- 01:25 all four experiments reported (l006 supported, l007 refuted, l008 supported, l009 supported). Handoff handoff-round5.md written and posted. Nothing running.
- 01:25 all four experiments reported (l006 supported, l007 refuted, l008 supported, l009 supported). Handoff handoff-round5.md written and posted. Nothing running.
