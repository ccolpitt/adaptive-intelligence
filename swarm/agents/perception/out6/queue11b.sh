#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/perception
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while kill -0 4060345 2>/dev/null; do sleep 10; done
taskset -c 11 ../../.venv/bin/python experiments/exp_095_rungs_longer.py run --out /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/perception/out6 --seeds 9501,9502 > /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/perception/out6/exp095.log 2>&1
