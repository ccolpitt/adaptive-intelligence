cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
taskset -c 5 .venv/bin/python .worktrees/games/growing_networks/work/lookahead/play_real.py /home/cmcol/.kiro/crew/scratch/092a92a8/lk/ck/net155_s13551_r1.pt 8 swarm/agents/lookahead/runs/real8_net155_s13551_r1.json >> swarm/agents/lookahead/runs/real8.log 2>&1
