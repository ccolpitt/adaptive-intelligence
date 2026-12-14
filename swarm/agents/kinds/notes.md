# notes, kinds, round eleven (start 23:18 UTC 13 Dec by machine clock; stop by 01:48)
- code: growing_networks/work/kinds/kinds.py (kinds, tasks, fixed(), grow()); gradient check passes (1e-10) for add, prod, group, max, eq, div, run; gate/mask have straight-through gradient by design (fd differs 0.01).
- 23:30 kinds001 registered and started (pid in k001.pid), rows_k001.jsonl
- 23:29 restarted k001 seed-major (anytime); plan stop ~00:05 with >=5 seeds. kinds002 registered (k002_rule.py). Time budget: step4 main arms next.
- 00:05 k001 stopped after 5 seeds (9100-9104), reported; k002 main arms started (k05 k0 addonly, seeds 9100-9105), pid k002.pid
- 00:22 k002 (6 seeds) done: charge 0.5 changes nothing (1.70 vs 1.65 kinds). registered kinds002b (kap3). chain1 = k003 leave-one-out running; chain2 queued: more seeds, kap3, kap10. Next: set arms, l2 mining, bundles.
- 00:40 kinds003 reported (refuted: removing max did not hurt; full menu worse than smaller on largest4). kinds004 registered (set arms). chain3 running (pid file): k004 sets, kap3 (6 seeds), l2 mining. chain2 killed.
- 00:52 results: kinds001 supported, 002 refuted, 003 refuted, 004 supported (but no set within 1.25x on all tasks via rule; capacity view in rep001b: smallest strict set = add,prod,mask,group,max; add,prod,group,max misses compare only). kinds005 (k006 rows) and 006 (k007 rows), kap10 queued/running (chain4-6).
