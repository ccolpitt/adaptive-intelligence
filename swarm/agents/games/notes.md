# games notes
Start: 2026-12-12 20:42 UTC (150 min -> stop by 23:10 UTC)

## Plan and decisions (updated as I go)
- 20:42 start. Working copy: .worktrees/games (branch swarm/games). Code added: `head_kind="fcn"` and `connect_n` in
  harness/agents/policy_value.py, `connect_n` in PerfectConnect4Model (budgeted_search.py) and parallel.py; driver
  experiments/games_run.py; registered exp-060 (experiments/exp_060_carry_over.py).
- Speed measured with 2 logical cores of one real core: Connect Four 1.6 s/game at search 200, 0.44 s/game at search 50;
  small game about 0.24 s/game at search 50. So everything uses search 50 (same in every arm), a declared deviation.
- Small game reaches exact 0.90 at ~600 games but crawls after (0.91 at 1,100). Pretrain capped at 3,000 games or exact 0.95.
- Connect Four cap 2,400 games per run (runs/CAP) to leave time for the interleave runs.
- Slots: A = logical 1,9 (runs.sh A, then runs_tail.sh); B = logical 2,10 (runs.sh B). Runs in swarm/agents/games/runs/NAME/log.jsonl
- score_long.sh (nice, cores 1,9): fresh-opening ladder + exact agreement (800 positions, seed 11) for par pol-00103, head pol-00150.
  The best policies were chosen by the standard 14-opening ladder score recorded in each cycle (not the fresh groups).
- Tests: first run overlapped my edits (invalid); rerun log in $KIROCREW_SCRATCH/tests2.log.
Round five start: Sat Dec 12 23:18:47 UTC 2026
- 23:35 round five: mix_s2/mix_s3 (exp-062) running (cores 1,9 / 2,10). queue.sh A/B (ml_s1..3 = exp-063/064 to 3,200 Connect Four games; scratch_s1..3 extended with --extend --no-cap) and queue_c.sh (three games, exp-065, after queue B) are waiting behind them. Patch scripts patch_ml.py, patch_cells.py were one-off edits to the working copy (long heredocs are refused by the host). Fine yardstick: harness/tasks/connect4_fine_yardstick.py.
- Restart after a crash: nohup swarm/agents/games/queue.sh A &, queue.sh B &, queue_c.sh & (all resumable, finished runs skipped).

## Round six restart (restart agent, started 14:25 UTC 13 Dec; stop by 16:05)
Stock-take of runs/r6 (curves.jsonl last games): FINISHED at 3,000 before the restart: base_s1, base_s2, s42_s1, s4_s1, conv2_s1, conv5_s1, c16_s1.
CUT OFF: c32_s1 (2,800), lr3e-3_s1 (2,200), lr3e-4_s1 (1,800), base_s3 (1,400; an extra third baseline).
Code (experiments/c4_curves.py, compare_runs.py, exp_066_design_sweep.py) uncommitted; exp-066 to 069 already registered (store/registry modified, uncommitted).
Resumed all four with queue6b.sh (adds base_s4 as a fourth baseline on the spare core). State is saved each cycle, so resume continues from last finished cycle.
Round seven start 15:37 UTC; stop by 18:07. queue7.sh launched 15:42
16:25 queue7b.sh launched (extends base_s1-4, s4_s1, s4_s2 to 6000 when core frees; hard stop 17:55). solved500.json done; analyze7.py ckpt|yard|designs. kept_hard added: rerun ckpt (ckpt_measures_v1.json is the old).
