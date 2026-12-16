#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/gamesmix
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
core=$1; shift
for s in "$@"; do for a in B30 B10 B100 A; do
  taskset -c $core /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python run_two_arm.py $s $a /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/runs12/exp143 >> /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/runs12/run143_core$core.log 2>&1
done; done
