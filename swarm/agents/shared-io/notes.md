# shared-io notes (scratch pad)

Started: Sat Dec 12 20:42:00 UTC 2026 (date -u). Deadline for handoff: 23:12 UTC (150 minutes).
Core 11 only, one thread. Code: growing_networks/work/shared_io/ (sio.py = model + protocol).

- 20:42 read README, ROUND3, ROUND4, brief, wiki pages. Claim posted.
- Protocol is written at the top of growing_networks/work/shared_io/sio.py.
- Tuning seeds are 100-103 (never used for headline). Headline seeds are 0-9 (fresh, 10 runs).
- Learned = right on every question with switched-off nodes (gate <= 0.5) truly off.
- 20:59 s001 restarted with max_steps 1000 (registered 2000) and sizes n8:[4,6,8,12], n16:[6,8,12,16]: 2000 steps was ~75 min; partial first run kept in e1_runs_2000steps_partial.jsonl
- 21:15 s001 reported (refuted 2/8 parts); s002,s003 reported; s005 (struct family mastery), s004 rerun with loss-based use, s006 hard gates queued on core 11
- 21:45 handoff written (swarm/agents/shared-io/handoff.md); experiments s001-s011 reported. Nothing running.
