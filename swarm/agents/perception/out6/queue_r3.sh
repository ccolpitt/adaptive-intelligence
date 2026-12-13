#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/perception
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 3 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python experiments/exp_091_count_pictures.py run --out /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/perception/out6/r2 --seeds 9104 --quick > /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/perception/out6/exp091_9104.log 2>&1 &
taskset -c 2 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python experiments/exp_094_rungs.py run --out /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/perception/out6/r2 --seeds 9402 --part a > /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/perception/out6/exp094_9402r.log 2>&1 &
wait
