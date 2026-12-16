#!/bin/bash
# usage: run141.sh CORE SEED...   runs arms B, A, C for each seed
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/gamesmix
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
core=$1; shift
for s in "$@"; do for a in B A C; do
  taskset -c $core /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python run_two_arm.py $s $a >> /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/runs12/run141_core$core.log 2>&1
done; done
