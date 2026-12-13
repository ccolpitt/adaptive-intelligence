# router notes (round 7), started 15:37 UTC, stop by 18:05 UTC
- Core 2 only. Own code: growing_networks/work/router/rlib.py (torch, 1 thread).
- Plan: 1 tasks needing >=8 hidden each; 2 gate that closes (soft penalty->harden; greedy removal); 3 gate from instruction; 4 regions/skill pressure; 5 ratio on 10 test seeds; 6 sequence.
- 16:05 r001 done (supported): separate nets on tasks2 (24 tasks, 8 bits; prod mod m >= k, sum mod m >= k, parity of 6-7 bits): median hidden 7, mean 6.75, per question ~62 mults, final train 2.7-3.3e9, search ~1.6e11 (3 seeds).
- rlib Shared (per-task 0/1 gate on shared v) could not fit 24 tasks with closed gates; switched to rnet.RNet: shared W1,b1; per-task bias G (additions), per-task out weight U, hard mask M.
- Soft L1 penalty on U then harden (rel 0.05): only 78-82% open at H=32. Prune-retrain (close 20% least |a*U| per task, fine-tune 1500 steps, reopen for failing tasks, halve f on failure): H=64 -> ~11.3 open per task, all 24 kept.
- r002 running (16:18 start): seed0 prune128 9.1 open (pq ratio 1.34), pen128 15.6 open; seed1 prune128 9.6 (1.41).
- r004 done, REFUTED on part 1 (inst_64 kept median 15/18). inst_128: 18/18 on 4 of 5 seeds, ~8.8 open, gate cost 8 mult/question amortised; held-back acc 0.62-0.67 vs nearest-instruction copy 0.71-0.75; held-back exact 0/6 every seed.
- r005 (sequence) started ~16:33; r003 (ratio, test seeds 100-109) to start after r002 with prune 128 (or 256 if better).
