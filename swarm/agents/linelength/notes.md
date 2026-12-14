# notes linelength (20261213, started 23:19 UTC, stop by 01:45)
- Code: .worktrees/games/growing_networks/work/linelength (llib.py, arms.py, run_jobs.py, register_all.py). Runs: swarm/agents/linelength/runs (not in git).
- exp-130..133 registered ~23:40. Launched run_all.sh (bash) at ~23:41; logs runs/logs/. Restart: re-run same command (resumable): cd work/linelength && EXPS="exp130 exp131 exp132 exp133" nohup bash run_all.sh &
- Only tuning before registering: 640-game speed test.
- 23:50 found: mixed (k=2 and k=3 in alternation) teaching collapsed to one move for every position at lr 2e-3 (in exp131 pretrains and the first exp132 ones). Fix: lr 1e-3 + gradient limit 0.3 for mixed stages only (llib._steady). Collapsed files moved to runs/discarded_collapsed. exp130 and the non-mixed exp131 arms are kept (unchanged code path).
- 23:55 relaunched run_all.sh with EXPS="exp131 exp132 exp133" (resumable). exp130 done: plain k3->k4 zero 0.816 (0.791-0.834) vs scratch 0.770; games to 0.90: 5/6 reach (3520-7680) vs scratch 3/6 (6720-8640).
- 01:20 all done; handoff.md written; exp130-134 reported (130-133 refuted, 134 supported). commit a75f03e. pytest 346 passed.
