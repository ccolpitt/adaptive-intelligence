cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/lookahead
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
while kill -0 $(cat /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/lookahead/runs/pid_exp152) 2>/dev/null; do sleep 20; done
for s in 13530 13531 13532; do
  taskset -c 5 $PY run152.py /home/cmcol/.kiro/crew/scratch/092a92a8/lk/data /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/lookahead/runs/exp154.jsonl 32 40000 $s 6 1.0 >> /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/lookahead/runs/exp154.log 2>&1
done
taskset -c 5 $PY run152.py /home/cmcol/.kiro/crew/scratch/092a92a8/lk/data /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/lookahead/runs/exp154.jsonl 32 40000 13532 6 0.0 >> /local/home/cmcol/projects/adaptive-intelligence/swarm/agents/lookahead/runs/exp154.log 2>&1
