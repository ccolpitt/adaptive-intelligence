cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/lookahead
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
taskset -c 6 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python build_data.py /home/cmcol/.kiro/crew/scratch/092a92a8/lk/data > /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/lookahead/runs/build_data.log 2>&1
