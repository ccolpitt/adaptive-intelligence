#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/gamesmix
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
core=$1; shift
for s in "$@"; do
  taskset -c $core /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python run_multi.py $s chooser090w /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/runs12/exp144 >> /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/runs12/run144_core$core.log 2>&1
done
