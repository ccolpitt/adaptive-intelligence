#!/bin/bash
# carry_s1 (resume) on slot B cores once mix_s1 is done
OUT=/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/runs
while pgrep -f "name mix_s1 " > /dev/null; do sleep 15; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games
taskset -c 2,10 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python experiments/games_run.py --name carry_s1 --seed 1 --plan small:3000,c4:3000 --budget 50 --workers 2 --stop-when 0.95 --out $OUT >> $OUT/carry_s1.out 2>&1
