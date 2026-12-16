cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/lookahead
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
for s in 13530 13531; do
for cell in "32 10000" "32 40000" "64 40000" "16 40000" "32 5000" "32 20000"; do
  set -- $cell
  taskset -c 5 $PY run152.py /home/cmcol/.kiro/crew/scratch/092a92a8/lk/data /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/lookahead/runs/exp152.jsonl $1 $2 $s 6 >> /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/lookahead/runs/exp152.log 2>&1
done
done
