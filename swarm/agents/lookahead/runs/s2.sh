cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/lookahead
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
taskset -c 5 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python run155.py /home/cmcol/.kiro/crew/scratch/092a92a8/lk/data /home/cmcol/.kiro/crew/scratch/092a92a8/lk/ck /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/lookahead/runs/exp155.jsonl 13551 2 > /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/lookahead/runs/exp155_s13551.log 2>&1
