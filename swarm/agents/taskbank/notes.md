# 20261213 notes, taskbank (round eleven)
Started 23:20 UTC 13 Dec 2026; must stop by 01:50 UTC.
- 23:20 read brief, README, ROUND11, wiki pages, ladder_v1.py, bridge.py.
- Stock bank counted: 61 named tasks in 12 skills (32 regenerated in bank.py, 29 kept as external list: games, ball world rungs P2-C4, seeing, hearing, selection).
- bank.py written (growing_networks/work/taskbank/): 69 new tasks in 12 new skills; every edge verified by code.
- check_bank.py passes (23:40): completeness, rule==alt, stock matches project files, no duplicates, edges, no loops, core scorer oracle.
- Found while checking: lit_sum was identical to count6 (replaced by lit_diff); stones move = remainder (identity, marked special); added stones_misere2 so the take-away skill has a non-identity edge.
- measure.py running in background on core 8 (pid in measure.pid), log measure.log, results measure_results.json (resumable).
- To do: stats script, page wiki/The task bank.md (table, Mermaid map, orders), handoff, ideas, board post.
