# perception notes
Start: Sat Dec 12 20:42:02 UTC 2026 (150 minutes; stop by 23:10 UTC)
- 20:42 start; exp-070 (first reader, refuted), exp-071 (second reader sweep), 072 views, 073 direct, 074 rungs. Scratch outputs in /home/cmcol/.kiro/crew/scratch/ff10f478/perception. Queue: queue.sh then queue2.sh.
Round five start: Sat Dec 12 23:18:48 UTC 2026
- 01:42 round five done; handoff-round5.md written. exp-075..079 results in swarm/agents/perception/out/, verdicts recorded, code committed on swarm/perception.
Round six restart (14:24 to ~15:30 UTC 13 Dec): all of exp-090..095 finished (095 re-run in full, 094 part A seed 9402 re-run, 091 recheck seed 9104). Verdicts recorded, code committed (a4acfac on swarm/perception). Handoff: handoff-round6.md. Tables: out6/tables-final.md. Nothing running.
Round seven start: Sun Dec 13 15:38:00 UTC 2026 (stop by 18:05 UTC)
Round 7 plan/log (start 15:37 UTC 13 Dec; stop by 18:05):
- code: perception/objects.py (shape x colour pictures); experiments exp_096 (ordered answer), 097 (shape x colour), 098 (two objects), 099 (fewer pictures), 100 (shared meaning, ordered code). Outputs in out7/{a,b}NNN/*.jsonl, logs out7/*.log.
- Queue: run096.sh -> run097.sh -> runrest.sh (098, 099, 100) on cores 11 (a) and 12 (b). If restarted: each script skips finished rows only for 096; others rerun by seed.
- 17:00 added exp-101 (colour-blind shape output) queued via run101.sh after runrest.sh
17:35 round 7 done: exp-096..101 verdicts recorded, handoff-round7.md written, nothing running.
