cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/lookahead
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
taskset -c 5 $PY run153.py /home/cmcol/.kiro/crew/scratch/092a92a8/lk/data /home/cmcol/.kiro/crew/scratch/092a92a8/lk/ck /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/lookahead/runs/exp153.jsonl 13541 2 > /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/lookahead/runs/exp153_s13541.log 2>&1
