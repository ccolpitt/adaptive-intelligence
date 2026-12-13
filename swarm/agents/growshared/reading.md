# Reading, `growshared`, round ten

I read no outside papers this round (no web search; nothing gone from memory either). What I used, all inside the repository and checked at the source:
- `wiki/Findings.md` N4, K1, L4, M4, M6, M2 (the yardstick and the 2.0 to 2.55 figure), and the round-eight and nine handoffs of `deepladder`, `decide`, `copyadapt`, `squeeze` (settings, ledger, what failed).
- `growing_networks/work/copyadapt/{cdl,cdh,crun,ccopy}.py`, `unrelated/ul.py`, `brackets/bnet.py`, `deepladder/dl.py`, read only, for the separate-network learner, the fixed shared network, the ledger and the ladder tasks.
What it suggested: grow the shared network the way `fresh_w` grows (warm-up, stall rule); count practice and tests; compare against separate networks run with the same code (not only `fresh_w`). Nothing here comes from the literature; "grow when learning stalls" and "check relatedness before sharing" echo the dynamic-architecture and task-routing ideas in continual learning, but I have not read those sources and do not rely on them.
