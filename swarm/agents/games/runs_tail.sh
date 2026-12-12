#!/bin/bash
# slot A, last: resume carry_s1 after the slot-A queue is empty
OUT=/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/runs
while pgrep -f "runs.sh A" > /dev/null; do sleep 30; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games
taskset -c 1,9 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python experiments/games_run.py --name carry_s1 --seed 1 --plan small:3000,c4:3000 --budget 50 --workers 2 --stop-when 0.95 --out $OUT >> $OUT/carry_s1.out 2>&1
