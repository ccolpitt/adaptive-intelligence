Start: Sat Dec 12 20:41:58 UTC 2026 (150 minutes: stop by 23:11 UTC)

## Code
- growing_networks/work/open_weights/ow.py: network, arms, work ledger (own code; core untouched).
  ow_v1_snapshot.py is ow.py as it was when ow001 ran (later edit only adds a `learned_id` field).
- ow001_main.py: main comparison (seeds 100-109). Done, refuted.
- ow002_cap.py: fixed-size cap (seeds 200-209). Running from 20:50.
- ow003_timetable.py: timetables and test frequency (seeds 300-309). Queued.
- ow004_old_tasks_move.py: old tasks re-routed onto newer nodes? (seeds 400-409). Queued.
- pilot1.py: pilot, seed 0 only. Settings (Adam 0.05, window 50, test every 10) chosen on seeds 0-2.

## Bugs found in the pilot
- The right-count returned by a training step is from before the update, so a task could be
  declared learned and then slip on that very step. Fixed: success is confirmed by a charged test.
- Freezing only the nodes with a nonzero ablation effect lets an old task drift when a node it
  reads weakly is later trained. Fixed: cut its unneeded connections first, then freeze every
  node it still reads.

## ow001 result (medians of 10 seeds, freeze work = 1.00)
Every arm keeps every task at 8, 16, 32 on both families. Work at 32 random: review 2.70,
mixed 2.52, joint8 3.89, together 3.14. Related 32: review 2.25, mixed 4.07, joint8 5.04,
together 3.77. Hidden at 32 random: freeze 21, joint8 14, together 11. Related 32: freeze 9.5,
joint8 7, together 6.

## Later (see handoff.md for the full account)
- ow002 supported, ow003 refuted (rare tests make growth explode), ow004 partly refuted
  (only joint re-teaching moves old tasks onto newer nodes), ow005 supported (cascade, same
  picture), ow006 supported, ow007 refuted on 1 of 8 parts (at a fixed size, mixed lessons of
  the weakest old tasks keep more tasks than freezing for 0.88-0.91 of its work in 3 of 4 settings).
- Ideas logged: i140-i143. Handoff written 22:05 UTC. Nothing running.
